"""Pure-function tests for the SolarScan ML Streamlit dashboard (app.py)."""

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app  # noqa: E402


SAMPLE_THRESHOLDS = {"conf_action": 0.33, "conf_uncertain": 0.05}


def _sample_result(findings_key: str = "findings", filename: str = "flight_01.jpg") -> dict:
    raw = {
        "policy_banner": app.TRIAGE_BANNER,
        "gsd_and_sahi": {"inference_mode": "sahi_sliced"},
        findings_key: [
            {
                "detection_id": "DET_001",
                "class_name": "MultiDiode",
                "confidence": 0.87,
                "priority": "High",
                "status_label": "Detected (human review required)",
                "bbox_xyxy": [10.0, 20.0, 100.0, 120.0],
                "suggested_action": "Suggested triage for human review (operator policy): Prioritize technician ground inspection.",
            },
            {
                "detection_id": "DET_002",
                "class_name": "SingleHotSpot",
                "confidence": 0.14,
                "priority": "Review",
                "status_label": "Uncertain, re-survey or review manually",
                "bbox_xyxy": [200.0, 210.0, 240.0, 250.0],
                "suggested_action": "Suggested triage for human review (operator policy): Low-confidence pattern; re-survey.",
            },
        ],
    }
    parsed = app.parse_inspection_report(
        raw,
        conf_action=SAMPLE_THRESHOLDS["conf_action"],
        conf_uncertain=SAMPLE_THRESHOLDS["conf_uncertain"],
    )
    return {
        "ok": True,
        "error": None,
        "filename": filename,
        "rgb_filename": "flight_01.png",
        "altitude_m": 18.0,
        "elapsed_sec": 1.25,
        "orig_bytes": b"fake-thermal",
        "rgb_bytes": b"fake-rgb",
        "ann_bytes": b"fake-annotated",
        "report_json": raw,
        "summary_txt": "Sample summary",
        "parsed": parsed,
        "timestamp": "2026-12-20 00:00 UTC",
    }


def test_match_rgb_to_thermal_by_stem():
    thermals = [{"name": "IMG_001.jpg", "bytes": b"a"}, {"name": "IMG_002.png", "bytes": b"b"}]
    rgbs = [{"name": "img_001.PNG", "bytes": b"r1"}, {"name": "EXTRA_999.jpg", "bytes": b"r2"}]
    matched, unmatched, rows = app.match_rgb_to_thermal(thermals, rgbs)
    assert "IMG_001.jpg" in matched
    assert matched["IMG_001.jpg"]["name"] == "img_001.PNG"
    assert "IMG_002.png" not in matched
    assert unmatched == ["EXTRA_999.jpg"]
    assert len(rows) == 2


def test_parse_inspection_report_findings_and_detections():
    for key in ("findings", "detections"):
        res = _sample_result(findings_key=key)
        p = res["parsed"]
        assert p["actionable_count"] == 1
        assert p["uncertain_count"] == 1
        assert p["high_count"] == 1
        assert p["highest_priority"] == "High"
        assert p["inference_mode"] == "sahi_sliced"
        assert p["findings"][0]["det_id"] == "DET_001"
        assert p["findings"][1]["low_confidence"] is True


def test_build_cache_key_changes_with_inputs(tmp_path: Path):
    w = tmp_path / "best.pt"
    w.write_bytes(b"weights-v1")
    k1 = app.build_cache_key(b"img1", 18.0, str(w), "cpu", None)
    k2 = app.build_cache_key(b"img1", 20.0, str(w), "cpu", None)
    k3 = app.build_cache_key(b"img1", 18.0, str(w), "mps", None)
    k4 = app.build_cache_key(b"img1", 18.0, str(w), "cpu", b"rgb1")
    assert len({k1, k2, k3, k4}) == 4


def test_csv_html_markdown_json_zip_and_escaping():
    res = _sample_result(filename='<script>alert("xss")</script>.jpg')
    results = [res]

    csv_text = app.build_findings_csv(results)
    rows = list(csv.reader(io.StringIO(csv_text)))
    assert rows[0] == ["image", "det_id", "class", "confidence", "priority", "status", "bbox", "action"]
    assert len(rows) == 3

    html_text = app.build_html_report(results, SAMPLE_THRESHOLDS)
    assert "<script>alert" not in html_text
    assert "&lt;script&gt;alert" in html_text
    assert "@media print" in html_text
    assert app.SCOPE_NOTICE in html_text

    md_text = app.build_markdown_summary(results, SAMPLE_THRESHOLDS)
    assert "<script>alert" not in md_text
    assert app.SCOPE_NOTICE in md_text

    json_text = app.build_combined_json(results, SAMPLE_THRESHOLDS)
    parsed_json = json.loads(json_text)
    assert parsed_json["scope_notice"] == app.SCOPE_NOTICE

    zbytes = app.build_zip_bundle(results, SAMPLE_THRESHOLDS)
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        names = set(zf.namelist())
        assert {"inspection_report.html", "findings_master.csv", "batch_report.json", "summary.md"} <= names


def test_claim_boundary_guard_no_forbidden_units_or_iec():
    results = [_sample_result()]
    exports = [
        app.build_findings_csv(results),
        app.build_html_report(results, SAMPLE_THRESHOLDS),
        app.build_markdown_summary(results, SAMPLE_THRESHOLDS),
        app.build_combined_json(results, SAMPLE_THRESHOLDS),
    ]
    forbidden = ["°C", "kW", "ΔT", "IEC TS 62446", "IEC 62446", "pass/fail"]
    for text in exports:
        for token in forbidden:
            assert token.lower() not in text.lower(), f"Forbidden token {token!r} found in export"


def test_load_thresholds_fails_loudly(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        app.load_thresholds(tmp_path / "missing.json")
