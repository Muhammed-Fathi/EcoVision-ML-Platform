"""Comprehensive backend tests for CP04 opt-in local dataset testing workspace."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from backend.config import REPO_ROOT, Settings
from backend.main import create_app


def _make_client(
    *,
    plant_dir: Path | None = None,
    air_dir: Path | None = None,
    forest_path: Path | None = None,
    browser_enabled: bool = True,
    experimental_uncertainty: bool = False,
    verify_hashes: bool = False,
) -> TestClient:
    settings = Settings(
        repo_root=REPO_ROOT,
        verify_hashes_on_startup=verify_hashes,
        local_dataset_browser_enabled=browser_enabled,
        local_plant_dataset_dir=plant_dir,
        local_air_quality_dir=air_dir,
        local_forest_data_path=forest_path,
        experimental_image_uncertainty_enabled=experimental_uncertainty,
    )
    app = create_app(settings)
    return TestClient(app)


def _write_prsa_csv(path: Path, station: str, hours: list[tuple[datetime, float | None, float | None]]) -> None:
    headers = [
        "No", "year", "month", "day", "hour",
        "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
        "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM", "station",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        for idx, (dt, pm25, pm10) in enumerate(hours, start=1):
            w.writerow([
                idx, dt.year, dt.month, dt.day, dt.hour,
                "NA" if pm25 is None else pm25,
                "NA" if pm10 is None else pm10,
                5.0, 20.0, 500.0, 40.0,
                10.5, 1015.0, 1.0, 0.0, "NW", 1.8, station,
            ])


def _covtype_line(
    *,
    elevation: int,
    wilderness_id: int,
    soil_id: int,
    cover_type: int,
) -> str:
    cont = [elevation, 51, 3, 258, 0, 510, 221, 232, 148, 6279]
    wa = [1 if i == wilderness_id else 0 for i in range(1, 5)]
    soil = [1 if i == soil_id else 0 for i in range(1, 41)]
    return ",".join(str(v) for v in [*cont, *wa, *soil, cover_type])


# ---------------------------------------------------------------------------
# Default-disabled, kill-switch, and localhost boundary enforcement
# ---------------------------------------------------------------------------
def test_local_datasets_disabled_when_not_configured():
    with _make_client() as client:
        for proj in ("images", "regression", "classification"):
            resp = client.get(f"/api/v1/local-datasets/{proj}/status")
            assert resp.status_code == 200
            data = resp.json()
            assert data["configured"] is False
            assert data["available"] is False
            assert data["reason"] == "not_configured"
            assert str(REPO_ROOT) not in json.dumps(data)
            assert "E:\\" not in json.dumps(data)

        # Unconfigured record endpoints return 503 cleanly.
        assert client.get("/api/v1/local-datasets/images/records").status_code == 503
        assert client.get("/api/v1/local-datasets/regression/sequence/random").status_code == 503
        assert client.get("/api/v1/local-datasets/classification/records/0").status_code == 503

        # CP03 default-disabled policy remains unchanged.
        schema = client.get("/api/v1/models/images/schema").json()
        assert schema["extra"]["uncertainty_policy"]["experimental_enabled"] is False
        assert schema["extra"]["uncertainty_policy"]["policy_active"] is False


def test_master_kill_switch_disables_configured_roots(tmp_path: Path):
    plant_dir = tmp_path / "plant"
    (plant_dir / "Apple___Apple_scab").mkdir(parents=True)
    Image.new("RGB", (64, 64), (10, 120, 30)).save(plant_dir / "Apple___Apple_scab" / "a.jpg")
    with _make_client(plant_dir=plant_dir, browser_enabled=False) as client:
        resp = client.get("/api/v1/local-datasets/images/status")
        assert resp.status_code == 200
        assert resp.json()["enabled"] is False
        assert resp.json()["available"] is False
        assert resp.json()["reason"] == "disabled"


def test_non_loopback_forwarded_request_rejected():
    with _make_client() as client:
        resp = client.get(
            "/api/v1/local-datasets/images/status",
            headers={"X-Forwarded-For": "203.0.113.42"},
        )
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "LOCAL_ACCESS_ONLY"


# ---------------------------------------------------------------------------
# Templates always available even when local datasets are not configured
# ---------------------------------------------------------------------------
def test_templates_available_without_local_data_and_free_of_targets():
    with _make_client() as client:
        reg_json = client.get("/api/v1/local-datasets/regression/templates/json")
        assert reg_json.status_code == 200
        payload = reg_json.json()
        assert len(payload["history"]) == 168
        assert "target_pm25_next_hour" not in payload
        assert "actual_next_hour_pm25" not in payload

        reg_csv = client.get("/api/v1/local-datasets/regression/templates/csv")
        assert reg_csv.status_code == 200
        rows = list(csv.reader(reg_csv.text.splitlines()))
        assert rows[0] == ["timestamp", "pm25", "pm10"]
        assert len(rows) == 169  # header + 168 trailing hours

        clf_json = client.get("/api/v1/local-datasets/classification/templates/json")
        assert clf_json.status_code == 200
        clf_payload = clf_json.json()
        assert "Cover_Type" not in clf_payload
        assert "Elevation" in clf_payload

        clf_csv = client.get("/api/v1/local-datasets/classification/templates/csv")
        assert clf_csv.status_code == 200
        c_rows = list(csv.reader(clf_csv.text.splitlines()))
        assert len(c_rows) == 2
        assert "Cover_Type" not in c_rows[0]
        assert len(c_rows[0]) == 12


# ---------------------------------------------------------------------------
# PlantVillage browser, security, split provenance, and real inference
# ---------------------------------------------------------------------------
def test_plant_browser_filters_pagination_security_and_real_inference(tmp_path: Path):
    root = tmp_path / "color"
    apple_dir = root / "Apple___Apple_scab"
    tomato_dir = root / "Tomato___healthy"
    unknown_dir = root / "Not_A_Class"
    apple_dir.mkdir(parents=True)
    tomato_dir.mkdir(parents=True)
    unknown_dir.mkdir(parents=True)

    # Copy real verified Apple scab sample if present locally, else synthesize.
    verified_sample = REPO_ROOT / "data" / "plant_disease" / "verified_samples" / "Apple___Apple_scab" / "03eccb1a-0368-4ac7-9f48-7546037b775a___FREC_Scab 3334.JPG"
    has_real_3334 = verified_sample.is_file()
    if has_real_3334:
        shutil.copy2(verified_sample, apple_dir / verified_sample.name)
    else:
        Image.new("RGB", (128, 128), (40, 140, 50)).save(apple_dir / "sample_scab.jpg")

    Image.new("RGB", (128, 128), (30, 160, 40)).save(apple_dir / "unmapped_custom.png")
    Image.new("RGB", (128, 128), (20, 180, 60)).save(tomato_dir / "tomato_leaf.jpg")
    # Unsupported format, dotfile, unknown dir, and symlink escape must all be ignored.
    (apple_dir / "notes.txt").write_text("ignore", encoding="utf-8")
    (apple_dir / ".hidden.jpg").write_bytes(b"hidden")
    Image.new("RGB", (64, 64), (10, 10, 10)).save(unknown_dir / "x.jpg")

    outside = tmp_path / "outside.jpg"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(outside)
    try:
        (apple_dir / "link_escape.jpg").symlink_to(outside)
    except OSError:
        pass

    with _make_client(plant_dir=root, experimental_uncertainty=False, verify_hashes=True) as client:
        status = client.get("/api/v1/local-datasets/images/status").json()
        assert status["available"] is True
        assert status["total_records"] == 3
        assert status["plant_count"] == 2
        assert status["class_count"] == 2
        # Never expose absolute filesystem paths.
        assert str(root) not in json.dumps(status)
        assert str(tmp_path) not in json.dumps(status)

        page = client.get("/api/v1/local-datasets/images/records?limit=2&offset=0").json()
        assert len(page["items"]) == 2
        assert page["total"] == 3
        assert page["has_more"] is True
        assert str(root) not in json.dumps(page)

        # Bounded limit check (>48 rejected by FastAPI validation).
        assert client.get("/api/v1/local-datasets/images/records?limit=500").status_code == 422

        # Filter by plant & split provenance.
        apple_page = client.get("/api/v1/local-datasets/images/records?plant=Apple").json()
        assert apple_page["total"] == 2
        splits_by_file = {item["filename"]: item["split"] for item in apple_page["items"]}
        assert splits_by_file["unmapped_custom.png"] == "unknown"
        if has_real_3334:
            assert splits_by_file[verified_sample.name] == "test"

        # Random selection & prev/next navigation.
        rand_rec = client.get("/api/v1/local-datasets/images/records/random?plant=Apple").json()
        assert rand_rec["record"]["plant"] == "Apple"
        assert rand_rec["total_in_scope"] == 2
        assert rand_rec["prev_record_id"] is not None or rand_rec["next_record_id"] is not None

        # Thumbnail returns valid JPEG with nosniff.
        rec_id = rand_rec["record"]["record_id"]
        thumb = client.get(f"/api/v1/local-datasets/images/records/{rec_id}/thumbnail")
        assert thumb.status_code == 200
        assert thumb.headers["content-type"] == "image/jpeg"
        assert thumb.headers.get("x-content-type-options") == "nosniff"
        assert thumb.content.startswith(b"\xff\xd8")

        # Malformed/traversal/unknown IDs rejected cleanly without leaking paths.
        for bad in ("..%2F..%2Fetc%2Fpasswd", "not-a-hex-id", "C%3A%5Csecret.jpg"):
            r = client.get(f"/api/v1/local-datasets/images/records/{bad}/thumbnail")
            assert r.status_code in (400, 404)
            assert str(tmp_path) not in r.text
        missing_id = "0" * 24
        assert client.get(f"/api/v1/local-datasets/images/records/{missing_id}/thumbnail").status_code == 404

        # Real Mode A inference via local dataset record endpoint.
        target_id = next(
            i["record_id"]
            for i in apple_page["items"]
            if i["filename"] == (verified_sample.name if has_real_3334 else "unmapped_custom.png")
        )
        pred_a = client.post(f"/api/v1/local-datasets/images/records/{target_id}/predict")
        assert pred_a.status_code == 200
        body_a = pred_a.json()
        assert body_a["source"]["type"] == "local_dataset"
        assert body_a["ground_truth"]["class_name"] == "Apple___Apple_scab"
        assert body_a["prediction_response"]["uncertainty"]["mode"] == "disabled"
        assert body_a["evaluation"]["status"] in ("evaluated_match", "evaluated_mismatch")
        assert str(tmp_path) not in json.dumps(body_a)

    # Real Mode B (experimental t=0.20) abstention on 3334.JPG!
    if has_real_3334:
        with _make_client(plant_dir=root, experimental_uncertainty=True, verify_hashes=True) as client_b:
            items = client_b.get("/api/v1/local-datasets/images/records?plant=Apple").json()["items"]
            id_3334 = next(i["record_id"] for i in items if i["filename"] == verified_sample.name)
            pred_b = client_b.post(f"/api/v1/local-datasets/images/records/{id_3334}/predict")
            assert pred_b.status_code == 200
            body_b = pred_b.json()
            assert body_b["prediction_response"]["uncertainty"]["abstained"] is True
            assert body_b["prediction_response"]["uncertainty"]["suppress_diagnosis"] is True
            assert body_b["evaluation"]["status"] == "withheld_abstained"
            assert body_b["evaluation"]["correct"] is None


def test_plant_symlink_root_rejected(tmp_path: Path):
    real = tmp_path / "real_color"
    (real / "Apple___Apple_scab").mkdir(parents=True)
    link = tmp_path / "sym_color"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation not supported in this environment.")
    with _make_client(plant_dir=link) as client:
        status = client.get("/api/v1/local-datasets/images/status").json()
        assert status["available"] is False
        assert status["reason"] == "symlink_rejected"
        assert str(tmp_path) not in json.dumps(status)


# ---------------------------------------------------------------------------
# Air quality historical selector: exact 168h, gap check, split provenance, no leakage
# ---------------------------------------------------------------------------
def test_air_quality_historical_sequence_splits_and_no_leakage(tmp_path: Path):
    # Include the exact train->validation boundary purge hour: 2015-12-20 07:00:00 (target 08:00:00).
    start = datetime(2015, 12, 12, 0, 0, 0)
    hours: list[tuple[datetime, float | None, float | None]] = []
    for i in range(210):
        dt = start + timedelta(hours=i)
        # Leave one gap at i==205 to test discontinuity rejection.
        if i == 205:
            continue
        pm25 = None if i == 202 else float(50 + (i % 40))
        hours.append((dt, pm25, float(80 + (i % 30))))

    _write_prsa_csv(
        tmp_path / "PRSA_Data_Aotizhongxin_20130301-20170228.csv",
        "Aotizhongxin",
        hours,
    )

    with _make_client(air_dir=tmp_path) as client:
        status = client.get("/api/v1/local-datasets/regression/status").json()
        assert status["available"] is True
        assert status["station_count"] == 1
        assert str(tmp_path) not in json.dumps(status)

        # Normal train row: 2015-12-20 06:00:00 (target 07:00:00 < 08:00:00).
        train_seq = client.get(
            "/api/v1/local-datasets/regression/sequence",
            params={"station": "Aotizhongxin", "timestamp": "2015-12-20 06:00:00"},
        )
        assert train_seq.status_code == 200
        body = train_seq.json()
        assert body["split"] == "train"
        assert body["has_observed_target"] is True
        assert len(body["input"]["history"]) == 168
        assert body["input"]["history"][-1]["timestamp"] == "2015-12-20 05:00:00"
        assert "actual_next_hour_pm25" not in body["input"]
        assert "target_pm25_next_hour" not in body["input"]
        assert body["prev_timestamp"] == "2015-12-20 05:00:00"
        assert body["next_timestamp"] == "2015-12-20 07:00:00"

        # Purged boundary row: 2015-12-20 07:00:00 (target 08:00:00 == train_end -> unknown).
        purged_seq = client.get(
            "/api/v1/local-datasets/regression/sequence",
            params={"station": "Aotizhongxin", "timestamp": "2015-12-20 07:00:00"},
        ).json()
        assert purged_seq["split"] == "unknown"

        # Validation row: 2015-12-20 08:00:00 (target 09:00:00).
        val_seq = client.get(
            "/api/v1/local-datasets/regression/sequence",
            params={"station": "Aotizhongxin", "timestamp": "2015-12-20 08:00:00"},
        ).json()
        assert val_seq["split"] == "validation"

        # Missing target at t+1h -> split unknown and actual_next_hour_pm25 None.
        missing_tgt_ts = (start + timedelta(hours=201)).strftime("%Y-%m-%d %H:00:00")
        miss_seq = client.get(
            "/api/v1/local-datasets/regression/sequence",
            params={"station": "Aotizhongxin", "timestamp": missing_tgt_ts},
        ).json()
        assert miss_seq["has_observed_target"] is False
        assert miss_seq["actual_next_hour_pm25"] is None
        assert miss_seq["split"] == "unknown"

        # Insufficient history (<168h) rejected.
        early = client.get(
            "/api/v1/local-datasets/regression/sequence",
            params={"station": "Aotizhongxin", "timestamp": "2015-12-13 00:00:00"},
        )
        assert early.status_code == 422

        # Discontinuous sequence right after gap rejected.
        after_gap = (start + timedelta(hours=206)).strftime("%Y-%m-%d %H:00:00")
        assert client.get(
            "/api/v1/local-datasets/regression/sequence",
            params={"station": "Aotizhongxin", "timestamp": after_gap},
        ).status_code == 422

        # Invalid station & malformed timestamp rejected.
        assert client.get(
            "/api/v1/local-datasets/regression/sequence",
            params={"station": "../etc", "timestamp": "2015-12-20 06:00:00"},
        ).status_code == 422
        assert client.get(
            "/api/v1/local-datasets/regression/sequence",
            params={"station": "Aotizhongxin", "timestamp": "2015-12-20 06:30:00"},
        ).status_code == 422

        # Random sequence works cleanly.
        rand_seq = client.get(
            "/api/v1/local-datasets/regression/sequence/random",
            params={"station": "Aotizhongxin", "split": "train"},
        )
        assert rand_seq.status_code == 200
        assert rand_seq.json()["split"] == "train"


# ---------------------------------------------------------------------------
# Forest cover byte-offset browser, no leakage, explicit split=unknown
# ---------------------------------------------------------------------------
def test_forest_cover_browser_no_target_leakage_and_bounds(tmp_path: Path):
    cov_path = tmp_path / "covtype.data"
    lines = [
        _covtype_line(elevation=2596, wilderness_id=1, soil_id=29, cover_type=5),
        _covtype_line(elevation=2804, wilderness_id=1, soil_id=12, cover_type=2),
        "bad,malformed,row",
        _covtype_line(elevation=3100, wilderness_id=3, soil_id=24, cover_type=1),
        _covtype_line(elevation=2950, wilderness_id=1, soil_id=29, cover_type=5),
    ]
    cov_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with _make_client(forest_path=cov_path, verify_hashes=True) as client:
        status = client.get("/api/v1/local-datasets/classification/status").json()
        assert status["available"] is True
        assert status["total_records"] == 4
        assert str(cov_path) not in json.dumps(status)
        counts = {c["class_id"]: c["count"] for c in status["class_counts"]}
        assert counts[5] == 2
        assert counts[2] == 1
        assert counts[1] == 1

        rec0 = client.get("/api/v1/local-datasets/classification/records/0?cover_type=5").json()
        assert rec0["record_id"] == 0
        assert rec0["split"] == "unknown"
        assert rec0["ground_truth"]["class_id"] == 5
        assert "Cover_Type" not in rec0["input"]
        assert rec0["input"]["Elevation"] == 2596
        assert rec0["input"]["Wilderness_Area"] == 1
        assert rec0["input"]["Soil_Type"] == 29
        assert rec0["prev_record_id"] is None
        assert rec0["next_record_id"] == 3
        assert rec0["total_in_scope"] == 2

        rand_c5 = client.get("/api/v1/local-datasets/classification/records/random?cover_type=5").json()
        assert rand_c5["ground_truth"]["class_id"] == 5
        assert rand_c5["split"] == "unknown"

        # Mismatched filter and out-of-range record ID rejected.
        assert client.get("/api/v1/local-datasets/classification/records/1?cover_type=5").status_code == 404
        assert client.get("/api/v1/local-datasets/classification/records/999").status_code == 404
        assert client.get("/api/v1/local-datasets/classification/records/0?cover_type=9").status_code == 422

        # Real classification inference accepts the returned input directly without modification.
        pred = client.post("/api/v1/predict/classification", json=rec0["input"])
        assert pred.status_code == 200
        assert pred.json()["project"] == "classification"
