"""Tests for pure-ASGI bounded request-body limits (with and without Content-Length)."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image
import pytest

from backend.config import REPO_ROOT, Settings
from backend.main import create_app


async def _send_raw_asgi_request(
    app: Any,
    *,
    method: str,
    path: str,
    headers: list[tuple[bytes, bytes]],
    chunks: list[bytes],
) -> tuple[int, dict[str, str], dict[str, Any]]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    idx = 0

    async def receive():
        nonlocal idx
        if idx < len(chunks):
            chunk = chunks[idx]
            idx += 1
            return {
                "type": "http.request",
                "body": chunk,
                "more_body": idx < len(chunks),
            }
        return {"type": "http.disconnect"}

    status_code = 0
    resp_headers: dict[str, str] = {}
    body_parts: list[bytes] = []

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
            for k, v in message.get("headers", []):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            body_parts.append(message.get("body", b""))

    await app(scope, receive, send)
    payload = json.loads(b"".join(body_parts).decode("utf-8"))
    return status_code, resp_headers, payload


def _build_multipart_body(boundary: str, filename: str, content_type: str, file_bytes: bytes) -> bytes:
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    return head + file_bytes + tail


def test_streaming_multipart_without_content_length_rejected_before_inference(monkeypatch):
    app = create_app(
        Settings(
            repo_root=REPO_ROOT,
            max_image_upload_bytes=2048,
            multipart_overhead_bytes=512,
            verify_hashes_on_startup=False,
        )
    )
    called = False

    def spy_predict(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("Model inference must not be reached on oversized requests")

    monkeypatch.setattr(app.state.prediction_service, "predict_images", spy_predict)

    # No Content-Length header; body streamed across multiple chunks exceeding 2560 B.
    chunks = [b"a" * 1024, b"b" * 1024, b"c" * 1024]
    status, headers, body = asyncio.run(
        _send_raw_asgi_request(
            app,
            method="POST",
            path="/api/v1/predict/images",
            headers=[(b"content-type", b"multipart/form-data; boundary=xyz")],
            chunks=chunks,
        )
    )
    assert status == 413
    assert body["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert headers.get("x-content-type-options") == "nosniff"
    assert called is False


def test_spoofed_small_content_length_still_rejected_by_streaming_guard(monkeypatch):
    app = create_app(
        Settings(
            repo_root=REPO_ROOT,
            max_image_upload_bytes=1024,
            multipart_overhead_bytes=256,
            verify_hashes_on_startup=False,
        )
    )
    called = False

    def spy_predict(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("Model inference must not be reached")

    monkeypatch.setattr(app.state.prediction_service, "predict_images", spy_predict)

    status, _headers, body = asyncio.run(
        _send_raw_asgi_request(
            app,
            method="POST",
            path="/api/v1/predict/images",
            headers=[
                (b"content-type", b"multipart/form-data; boundary=xyz"),
                (b"content-length", b"100"),  # lies about real size
            ],
            chunks=[b"x" * 800, b"y" * 800],
        )
    )
    assert status == 413
    assert body["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert called is False


@pytest.mark.parametrize(
    "bad_headers",
    [
        [(b"content-length", b"abc")],
        [(b"content-length", b"-42")],
        [(b"content-length", b"12.5")],
        [(b"content-length", b"100"), (b"content-length", b"200")],
    ],
)
def test_malformed_negative_and_conflicting_content_length_return_400(bad_headers):
    app = create_app(Settings(repo_root=REPO_ROOT, verify_hashes_on_startup=False))
    status, headers, body = asyncio.run(
        _send_raw_asgi_request(
            app,
            method="POST",
            path="/api/v1/predict/images",
            headers=[(b"content-type", b"multipart/form-data; boundary=xyz"), *bad_headers],
            chunks=[b""],
        )
    )
    assert status == 400
    assert body["error"]["code"] == "INVALID_CONTENT_LENGTH"
    assert headers.get("x-content-type-options") == "nosniff"


def test_oversized_json_regression_without_content_length_returns_413(monkeypatch):
    app = create_app(
        Settings(
            repo_root=REPO_ROOT,
            max_json_body_bytes=4096,
            verify_hashes_on_startup=False,
        )
    )
    called = False

    def spy_predict(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("Regression inference must not run on oversized JSON body")

    monkeypatch.setattr(app.state.prediction_service, "predict_regression", spy_predict)

    huge_json = b'{"pad":"' + b"z" * 5000 + b'"}'
    status, _headers, body = asyncio.run(
        _send_raw_asgi_request(
            app,
            method="POST",
            path="/api/v1/predict/regression",
            headers=[(b"content-type", b"application/json")],
            chunks=[huge_json[:2500], huge_json[2500:]],
        )
    )
    assert status == 413
    assert body["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert called is False


def test_valid_near_limit_multipart_and_full_168h_regression_payload():
    # Near-limit valid image upload (multipart body fits within image + overhead budget).
    img_buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(10, 120, 40)).save(img_buf, format="PNG")
    img_bytes = img_buf.getvalue()
    boundary = "eco-near-limit"
    multipart_bytes = _build_multipart_body(boundary, "leaf.png", "image/png", img_bytes)

    app_img = create_app(
        Settings(
            repo_root=REPO_ROOT,
            max_image_upload_bytes=len(img_bytes) + 16,
            multipart_overhead_bytes=512,
            verify_hashes_on_startup=True,
        )
    )
    app_img.state.registry.initialize()
    # Confirm upload passes middleware + validation (hits real inference or returns 200).
    status, headers, body = asyncio.run(
        _send_raw_asgi_request(
            app_img,
            method="POST",
            path="/api/v1/predict/images",
            headers=[
                (b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii")),
                (b"origin", b"http://localhost:5173"),
            ],
            chunks=[multipart_bytes[:128], multipart_bytes[128:]],
        )
    )
    assert status == 200
    assert body["project"] == "images"
    assert headers.get("access-control-allow-origin") == "http://localhost:5173"

    # Full real 168-hour regression demo payload passes default 1 MiB JSON budget cleanly
    # even without Content-Length.
    demo = json.loads((REPO_ROOT / "results/regression/demo_inputs.json").read_text(encoding="utf-8"))[0]
    raw_demo = json.dumps(demo).encode("utf-8")
    assert len(raw_demo) < 1 * 1024 * 1024
    app_reg = create_app(Settings(repo_root=REPO_ROOT, verify_hashes_on_startup=True))
    app_reg.state.registry.initialize()
    r_status, _r_headers, r_body = asyncio.run(
        _send_raw_asgi_request(
            app_reg,
            method="POST",
            path="/api/v1/predict/regression",
            headers=[(b"content-type", b"application/json")],
            chunks=[raw_demo[:4096], raw_demo[4096:]],
        )
    )
    assert r_status == 200
    assert r_body["history_hours_used"] == 168


def test_cors_header_preserved_on_413_error_response():
    app = create_app(
        Settings(
            repo_root=REPO_ROOT,
            max_json_body_bytes=64,
            verify_hashes_on_startup=False,
        )
    )
    status, headers, body = asyncio.run(
        _send_raw_asgi_request(
            app,
            method="POST",
            path="/api/v1/predict/classification",
            headers=[
                (b"content-type", b"application/json"),
                (b"origin", b"http://localhost:5173"),
                (b"content-length", b"512"),
            ],
            chunks=[b"{}"],
        )
    )
    assert status == 413
    assert body["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert headers.get("access-control-allow-origin") == "http://localhost:5173"
