"""Automated verification suite for the thermal solar inspection pipeline (Task 5b).

Covers:
1. Skydroid C13 GSD math and heuristic SAHI switching.
2. Zero cross-split group overlap and locked frozen_test.csv SHA-256 integrity.
3. Exact 8-class remediation.yaml coverage, non-radiometric wording, and fail-loudly policy.
4. Inspection report JSON schema and non-downgrading RGB soiling cross-check.
5. georef.py pixel -> ground -> pixel round-trip (nadir + off-nadir) and tilt limits.
6. georef.py cross-frame de-duplication, N-frame / T-second confirmation, and layout fallback.
7. Presence of committed PROTOCOL_ADDENDUM.md and LIMITATIONS.md disclosures.
"""
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from georef import (  # noqa: E402
    FrameDetection,
    FrameTelemetry,
    cluster_and_confirm_defects,
    enu_to_latlon,
    latlon_to_enu,
    load_remediation_rules,
    load_sensor_config,
    project_detections,
    project_enu_to_pixel,
    project_pixel_to_enu,
)
from inspect_panel import (  # noqa: E402
    GSD_BASIS_STR,
    apply_triage_rules,
    compute_gsd_and_sahi_decision,
    inspect_single_image,
    load_configs,
)


def test_gsd_math_and_sahi_switching():
    sensor_cfg, _ = load_configs()
    # Exact formula: GSD = (12e-6 / 9.1e-3) * altitude_m
    for alt in (12.0, 18.0, 26.0):
        g = compute_gsd_and_sahi_decision(alt, sensor_cfg)
        expected_gsd = (12.0e-6 / 9.1e-3) * alt
        assert abs(g["gsd_m_per_px"] - expected_gsd) < 1e-5
        assert abs(g["expected_single_cell_px"] - (0.15 / expected_gsd)) < 0.05
        assert abs(g["expected_module_length_px"] - (2.27 / expected_gsd)) < 0.1
        assert abs(g["expected_module_width_px"] - (1.13 / expected_gsd)) < 0.1
        assert g["gsd_basis"] == GSD_BASIS_STR
        assert g["sahi_threshold_is_heuristic"] is True

    # Switching behavior around configured min_cell_px_before_sahi
    thr = float(sensor_cfg["sahi_heuristic"]["min_cell_px_before_sahi"])
    alt_below = (0.15 / (thr + 1.5)) / (12.0e-6 / 9.1e-3)
    alt_above = (0.15 / max(1.0, thr - 1.5)) / (12.0e-6 / 9.1e-3)
    assert compute_gsd_and_sahi_decision(alt_below, sensor_cfg)["use_sahi"] is False
    assert compute_gsd_and_sahi_decision(alt_above, sensor_cfg)["use_sahi"] is True


def test_zero_split_group_overlap_and_frozen_test_hash():
    splits_df = pd.read_csv(ROOT / "splits" / "splits.csv")
    tr_g = set(splits_df[splits_df["new_split"] == "train"]["group_id"])
    va_g = set(splits_df[splits_df["new_split"] == "val"]["group_id"])
    te_g = set(splits_df[splits_df["new_split"] == "test"]["group_id"])
    assert len(tr_g & va_g) == 0, "train and val share group_id!"
    assert len(tr_g & te_g) == 0, "train and test share group_id!"
    assert len(va_g & te_g) == 0, "val and test share group_id!"

    # Check frozen_test.csv SHA-256 matches recorded split metadata
    split_meta = json.loads((ROOT / "reports" / "leakage_and_splits.json").read_text())
    expected_sha = split_meta["clean_dataset"]["frozen_test_sha256"]
    actual_sha = hashlib.sha256((ROOT / "splits" / "frozen_test.csv").read_bytes()).hexdigest()
    assert actual_sha == expected_sha, f"frozen_test.csv SHA mismatch: {actual_sha} != {expected_sha}"


def test_remediation_class_coverage_and_non_radiometric_wording():
    if not (ROOT / "dataset_clean" / "data.yaml").exists():
        pytest.skip("dataset_clean/data.yaml is intentionally excluded from Git")
    data_cfg = yaml.safe_load((ROOT / "dataset_clean" / "data.yaml").read_text())
    rem_path = ROOT / "configs" / "remediation.yaml"
    rem_cfg = yaml.safe_load(rem_path.read_text())

    ds_classes = set(data_cfg["names"].values())
    rem_classes = set(rem_cfg["classes"].keys())
    assert rem_classes == ds_classes, f"Class mismatch: missing={ds_classes - rem_classes}, extra={rem_classes - ds_classes}"

    allowed_prios = {"Review", "Low", "Medium", "High"}
    banner = "Suggested triage for human review (operator policy)"
    assert rem_cfg["policy_banner"] == banner
    for cname, rule in rem_cfg["classes"].items():
        assert rule["priority"] in allowed_prios, f"Bad priority for {cname}: {rule['priority']}"
        assert banner in rule["suggested_action"], f"Missing policy banner in {cname}"

    text_low = rem_path.read_text().lower()
    for pat, desc in [
        (r"°\s*[cfk]\b", "temperature unit"),
        (r"\b(celsius|fahrenheit|kelvin|delta[\s-]?t)\b", "temperature wording"),
        (r"\d+\s*%", "numeric percentage"),
        (r"\breplace(d|ment|s)?\b", "hard replace verdict"),
    ]:
        assert not re.findall(pat, text_low), f"Forbidden {desc} found in remediation.yaml"

    # Fail-loudly check on unknown class (no silent keyword fallback)
    raised = False
    try:
        apply_triage_rules(
            [{"class_name": "InventedHotspotClass", "confidence": 0.9, "bbox_xyxy": [1, 2, 3, 4]}],
            rem_cfg, 0.35, 0.12
        )
    except KeyError:
        raised = True
    assert raised, "Expected KeyError on unknown fault class"


def test_inspect_panel_json_schema_and_rgb_crosscheck():
    val_imgs = sorted((ROOT / "dataset_clean" / "val" / "images").glob("*"))
    if not val_imgs:
        pytest.skip("dataset_clean val images are intentionally excluded from Git")
    assert len(val_imgs) > 0
    mock_dets = [
        {"class_name": "SingleHotSpot", "confidence": 0.85, "bbox_xyxy": [100.0, 120.0, 150.0, 170.0]},
        {"class_name": "MultiDiode", "confidence": 0.18, "bbox_xyxy": [200.0, 210.0, 245.0, 255.0]},
        {"class_name": "SingleByPassed", "confidence": 0.04, "bbox_xyxy": [10.0, 10.0, 30.0, 30.0]},
    ]
    mock_rgb = {
        "predicted_label": "Bird-drop",
        "confidence": 0.81,
        "rgb_image": "mock.jpg",
        "caveat": "Track B RGB classifier trained on close-up photos; unvalidated at 18 m drone GSD.",
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        rep = inspect_single_image(
            image_path=val_imgs[0],
            altitude_m=18.0,
            out_dir=Path(tmpdir),
            conf_action=0.35,
            conf_uncertain=0.12,
            rgb_override_result=mock_rgb,
            mock_detections=mock_dets,
        )
        required_keys = {
            "schema_version", "timestamp_utc", "policy_banner", "claim_boundary",
            "gsd_basis", "image_path", "image_width_px", "image_height_px",
            "conf_action", "conf_uncertain", "gsd_and_sahi", "rgb_crosscheck",
            "summary_counts", "findings", "artifacts",
        }
        assert required_keys.issubset(rep.keys())
        assert rep["gsd_basis"] == GSD_BASIS_STR
        assert rep["summary_counts"] == {"total": 2, "actionable": 1, "uncertain": 1}
        assert rep["findings"][0]["priority"] == "Medium"  # Must NOT downgrade priority
        assert "possible soiling: clean, then re-survey to confirm" in rep["findings"][0]["rgb_crosscheck_note"]
        assert rep["findings"][1]["status_label"] == "Uncertain, re-survey or review manually"
        assert Path(rep["artifacts"]["annotated_image"]).exists()
        assert Path(rep["artifacts"]["report_json"]).exists()
        assert Path(rep["artifacts"]["summary_txt"]).exists()


def test_georef_pixel_ground_pixel_roundtrip():
    intr = load_sensor_config()
    cases = [
        (0.0, -90.0, 0.0, 320.0, 256.0),
        (90.0, -90.0, 0.0, 120.5, 410.25),
        (37.0, -80.0, 5.0, 480.0, 115.0),
        (215.0, -78.0, -6.0, 75.25, 390.75),
    ]
    for yaw, pitch, roll, u0, v0 in cases:
        e, n, tilt = project_pixel_to_enu(u0, v0, 12.5, -8.25, 18.0, yaw, pitch, roll, intr)
        assert tilt <= 15.0 + 1e-6
        uv = project_enu_to_pixel(e, n, 12.5, -8.25, 18.0, yaw, pitch, roll, intr)
        assert uv is not None
        assert math.hypot(uv[0] - u0, uv[1] - v0) < 1e-6

    # Verify WGS84 ENU <-> lat/lon round-trip accuracy (< 1 mm over 100 m)
    olat, olon = 21.1458, 79.0882
    lat, lon = enu_to_latlon(45.2, -63.8, olat, olon)
    e_back, n_back = latlon_to_enu(lat, lon, olat, olon)
    assert math.hypot(e_back - 45.2, n_back - (-63.8)) < 1e-3

    # Verify excessive off-nadir tilt (> 15 deg) fails loudly
    too_tilted = False
    try:
        project_pixel_to_enu(320.0, 256.0, 0.0, 0.0, 18.0, 0.0, -65.0, 0.0, intr)
    except ValueError:
        too_tilted = True
    assert too_tilted, "Expected ValueError when off-nadir tilt exceeds 15 deg"


def test_georef_deduplication_and_n_frame_confirmation():
    intr = load_sensor_config()
    rem = load_remediation_rules()
    olat, olon = 21.1458, 79.0882

    tel_map = {
        "f0": FrameTelemetry("f0", 0.0, olat, olon, 18.0, yaw_deg=0.0, gimbal_pitch_deg=-90.0),
        "f1": FrameTelemetry("f1", 0.4, olat, olon, 18.0, yaw_deg=0.0, gimbal_pitch_deg=-90.0),
        "f2": FrameTelemetry("f2", 1.5, olat, olon, 18.0, yaw_deg=0.0, gimbal_pitch_deg=-90.0),
    }
    dets = [
        # Pair A: same class, ~0.2 m apart, 1.5 s apart -> merged & CONFIRMED
        FrameDetection("f0", "SingleHotSpot", 0.80, (310, 246, 330, 266)),
        FrameDetection("f2", "SingleHotSpot", 0.86, (318, 250, 338, 270)),
        # Pair B: same class, ~0.1 m apart, only 0.4 s apart (< 1.0 s rule) -> merged but UNCONFIRMED
        FrameDetection("f0", "SingleDiode", 0.72, (110, 110, 130, 130)),
        FrameDetection("f1", "SingleDiode", 0.75, (114, 112, 134, 132)),
        # Single C: 1 frame only -> UNCONFIRMED
        FrameDetection("f2", "MultiHotSpot", 0.88, (500, 400, 530, 430)),
    ]
    proj, (ol, on) = project_detections(dets, tel_map, intr)
    defects = cluster_and_confirm_defects(proj, ol, on, intr, rem, layout_panels=None)

    assert len(defects) == 3, f"Expected 3 clusters (from 5 raw detections), got {len(defects)}"
    by_cls = {d["class_name"]: d for d in defects}
    assert by_cls["SingleHotSpot"]["status"] == "confirmed"
    assert by_cls["SingleHotSpot"]["supporting_frames"] == 2
    assert by_cls["SingleHotSpot"]["time_span_s"] >= 1.0
    assert by_cls["SingleHotSpot"]["layout_status"] == "no layout file, panel ID unavailable"
    assert by_cls["SingleDiode"]["status"] == "unconfirmed, needs re-survey"
    assert by_cls["SingleDiode"]["supporting_frames"] == 2
    assert by_cls["MultiHotSpot"]["status"] == "unconfirmed, needs re-survey"
    assert by_cls["MultiHotSpot"]["supporting_frames"] == 1


def test_protocol_addendum_and_limitations_exist():
    add_txt = (ROOT / "PROTOCOL_ADDENDUM.md").read_text()
    lim_txt = (ROOT / "LIMITATIONS.md").read_text()
    assert "p4_palette_robust" in add_txt
    assert "Simulated pipeline integration test, not field validation" in add_txt
    for phrase in [
        "cross-site",
        "Skydroid C13",
        "proxy",
        "StringReversedPolarity",
        "close-up",
        "GNSS",
    ]:
        assert phrase.lower() in lim_txt.lower(), f"Missing '{phrase}' in LIMITATIONS.md"


if __name__ == "__main__":
    tests = [
        test_gsd_math_and_sahi_switching,
        test_zero_split_group_overlap_and_frozen_test_hash,
        test_remediation_class_coverage_and_non_radiometric_wording,
        test_inspect_panel_json_schema_and_rgb_crosscheck,
        test_georef_pixel_ground_pixel_roundtrip,
        test_georef_deduplication_and_n_frame_confirmation,
        test_protocol_addendum_and_limitations_exist,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)}/{len(tests)} tests passed.")
