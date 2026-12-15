"""Tests for single-port production serving of frontend/dist through FastAPI (A4-CP03).

Verifies:
- Root and all six SPA routes serve index.html when built (GET and HEAD).
- Backend-only behavior is preserved when frontend/dist/index.html is absent.
- Hashed static assets and favicon serve safely with nosniff and cache headers.
- Unknown /api routes never return SPA HTML.
- Missing static assets, dotfiles, disallowed extensions, path traversal, and
  symlink escapes are rejected cleanly with structured JSON 404 responses.
- /docs, /redoc, /openapi.json, and /api/v1/* endpoints remain intact.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.config import REPO_ROOT, Settings
from backend.main import create_app


def _make_fake_dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)
    (dist / "index.html").write_text(
        '<!doctype html><html><head><title>EcoVision Test</title></head><body><div id="root"></div></body></html>',
        encoding="utf-8",
    )
    (dist / "favicon.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")
    (assets / "index-abc123.js").write_text("console.log('ecovision');", encoding="utf-8")
    (assets / "index-abc123.css").write_text("body{color:#0D2818;}", encoding="utf-8")
    # Disallowed/sensitive files dropped inside dist should still never be served.
    (dist / ".env").write_text("SECRET=should_never_leak", encoding="utf-8")
    (dist / "leak.joblib").write_bytes(b"fake-model")
    (dist / "leak.py").write_text("print('no')", encoding="utf-8")
    (assets / "bundle.js.map").write_text("{}", encoding="utf-8")
    return dist


def test_backend_only_mode_without_frontend_build(tmp_path: Path):
    missing_dist = tmp_path / "nonexistent_dist"
    app = create_app(Settings(repo_root=REPO_ROOT, frontend_dist_dir=missing_dist))
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        body = root.json()
        assert body["service"] == "ecovision-backend"
        assert body["frontend_build_available"] is False
        assert body["openapi_url"] == "/openapi.json"

        # SPA routes return structured JSON 404 when build is absent.
        spa = client.get("/air-quality")
        assert spa.status_code == 404
        assert spa.json()["error"]["code"] == "NOT_FOUND"
        assert "text/html" not in spa.headers.get("content-type", "")

        assert client.get("/api/v1/health/live").status_code == 200
        assert client.get("/openapi.json").status_code == 200


def test_production_single_port_spa_routes_and_assets(tmp_path: Path):
    dist = _make_fake_dist(tmp_path)
    app = create_app(Settings(repo_root=REPO_ROOT, frontend_dist_dir=dist))
    with TestClient(app) as client:
        # All 6 routes (plus trailing slash and HEAD) serve HTML.
        for route in ("/", "/air-quality", "/forest-cover", "/plant-disease", "/performance", "/datasets"):
            resp = client.get(route)
            assert resp.status_code == 200, route
            assert "text/html" in resp.headers["content-type"]
            assert "EcoVision Test" in resp.text
            assert resp.headers.get("x-content-type-options") == "nosniff"
            assert resp.headers.get("cache-control") == "no-cache"

            head = client.head(route)
            assert head.status_code == 200, f"HEAD {route}"

            if route != "/":
                slashed = client.get(route + "/")
                assert slashed.status_code == 200, route + "/"
                assert "text/html" in slashed.headers["content-type"]

        # Hashed assets and favicon.
        js = client.get("/assets/index-abc123.js")
        assert js.status_code == 200
        assert "javascript" in js.headers["content-type"]
        assert "immutable" in js.headers.get("cache-control", "")
        assert js.headers.get("x-content-type-options") == "nosniff"
        assert "ecovision" in js.text

        css = client.get("/assets/index-abc123.css")
        assert css.status_code == 200
        assert "text/css" in css.headers["content-type"]
        assert "immutable" in css.headers.get("cache-control", "")

        fav = client.get("/favicon.svg")
        assert fav.status_code == 200
        assert "image/svg+xml" in fav.headers["content-type"]

        # OpenAPI / docs / redoc / API endpoints preserved.
        assert client.get("/docs").status_code == 200
        assert client.get("/redoc").status_code == 200
        assert client.get("/openapi.json").status_code == 200
        assert client.get("/api/v1/health/ready").status_code == 200


def test_unknown_api_and_static_security_never_return_spa_html(tmp_path: Path):
    dist = _make_fake_dist(tmp_path)
    secret_outside = tmp_path / "outside.txt"
    secret_outside.write_text("TOP_SECRET_DATA", encoding="utf-8")
    escape_link = dist / "escape.txt"
    try:
        escape_link.symlink_to(secret_outside)
        symlink_created = True
    except OSError:
        symlink_created = False

    app = create_app(Settings(repo_root=REPO_ROOT, frontend_dist_dir=dist))
    with TestClient(app) as client:
        # Unknown API endpoints must ALWAYS return structured JSON 404 (never HTML).
        for method, path in (
            ("GET", "/api"),
            ("GET", "/api/unknown"),
            ("GET", "/api/v1/does-not-exist"),
            ("POST", "/api/v1/does-not-exist"),
            ("GET", "/api/v2/models"),
        ):
            resp = client.request(method, path)
            assert resp.status_code == 404, (method, path)
            assert "application/json" in resp.headers["content-type"]
            assert resp.json()["error"]["code"] == "NOT_FOUND"
            assert "<!doctype html" not in resp.text.lower()

        # Missing assets, unknown routes, sensitive repo paths, traversal, dotfiles, disallowed exts.
        blocked_paths = [
            "/assets/missing-chunk.js",
            "/nonexistent-page",
            "/models/regression/best_model.joblib",
            "/requirements.txt",
            "/backend/main.py",
            "/data/plant_disease/manifest.json",
            "/.env",
            "/leak.joblib",
            "/leak.py",
            "/assets/bundle.js.map",
            "/%2e%2e/requirements.txt",
            "/assets/%2e%2e/%2e%2e/requirements.txt",
            "/assets/..%5c..%5crequirements.txt",
        ]
        if symlink_created:
            blocked_paths.append("/escape.txt")

        for path in blocked_paths:
            resp = client.get(path)
            assert resp.status_code in (400, 404), (path, resp.status_code, resp.text)
            assert "text/html" not in resp.headers.get("content-type", ""), path
            assert "TOP_SECRET_DATA" not in resp.text
            assert "SECRET=should_never_leak" not in resp.text
            assert "fake-model" not in resp.text


@pytest.mark.skipif(
    not (REPO_ROOT / "frontend" / "dist" / "index.html").is_file(),
    reason="frontend/dist build not present",
)
def test_real_built_frontend_dist_served_by_fastapi():
    app = create_app(Settings(repo_root=REPO_ROOT))
    with TestClient(app) as client:
        for route in ("/", "/air-quality", "/forest-cover", "/plant-disease", "/performance", "/datasets"):
            resp = client.get(route)
            assert resp.status_code == 200, route
            assert "text/html" in resp.headers["content-type"]
            assert "EcoVision" in resp.text
            assert 'id="root"' in resp.text

        assert client.get("/api/v1/health/ready").status_code == 200
        bad_api = client.get("/api/v1/not-real")
        assert bad_api.status_code == 404
        assert bad_api.json()["error"]["code"] == "NOT_FOUND"
        assert client.get("/models/regression/best_model.joblib").status_code == 404
