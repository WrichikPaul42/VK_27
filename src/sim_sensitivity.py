"""Phase 3B: Non-circular localization sensitivity test (mismatched physical error sources).

Unlike the Option B self-consistency test, this injects unmodeled physical errors into the
ground-truth image formation while georef.py runs with nominal spec parameters, producing a
ranked sensitivity table of which error source hurts localization most.
"""
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from georef import (  # noqa: E402
    FrameDetection,
    FrameTelemetry,
    cluster_and_confirm_defects,
    enu_to_latlon,
    load_layout_panels,
    load_remediation_rules,
    load_sensor_config,
    project_detections,
    project_enu_to_pixel,
)
from sim_flight_test import (  # noqa: E402
    ORIGIN_LAT,
    ORIGIN_LON,
    build_synthetic_farm_layout,
    generate_lawnmower_trajectory,
    score_defects_against_gt,
)


def run_mismatched_scenario(
    name: str,
    panels: List[dict],
    known_faults: List[dict],
    layout_panels: List[dict],
    intr,
    rem,
    focal_err_pct: float = 0.0,
    radial_k1: float = 0.0,
    gimbal_bias_deg: float = 0.0,
    time_offset_s: float = 0.0,
    agl_err_m: float = 0.0,
    terrain_slope_deg: float = 0.0,
    panel_elev_m: float = 0.0,
    recall_prob: float = 0.85,
    n_repeated_reflections: int = 0,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    true_poses, tel_map, (bias_e, bias_n) = generate_lawnmower_trajectory(
        agl_m=18.0, speed_mps=3.5, hz=10.0, gnss_bias_m=0.0, seed=seed
    )
    # Apply unmodeled telemetry biases (gimbal bias, altitude error, timestamp lag along track)
    perturbed_tel: Dict[str, FrameTelemetry] = {}
    for idx, pose in enumerate(true_poses):
        fid = pose["frame_id"]
        t = tel_map[fid]
        # Timestamp offset shifts reported drone position along flight velocity (3.5 m/s N/S)
        v_n = 3.5 if abs(pose["yaw_deg"] % 360.0) < 90.0 else -3.5
        dn_lag = v_n * time_offset_s
        lat_p, lon_p = enu_to_latlon(pose["east_m"] + float(rng.normal(0, 0.08)), pose["north_m"] + dn_lag + float(rng.normal(0, 0.08)), ORIGIN_LAT, ORIGIN_LON)
        perturbed_tel[fid] = FrameTelemetry(
            frame_id=fid,
            timestamp_s=t.timestamp_s,
            lat=lat_p,
            lon=lon_p,
            agl_m=t.agl_m + agl_err_m,
            yaw_deg=t.yaw_deg,
            gimbal_pitch_deg=t.gimbal_pitch_deg + gimbal_bias_deg,
            gimbal_roll_deg=t.gimbal_roll_deg + 0.5 * gimbal_bias_deg,
            gnss_uncertainty_m=1.5,
        )

    # True camera intrinsics with focal-length mismatch
    from copy import deepcopy
    true_intr = deepcopy(intr)
    true_intr.fx_px = intr.fx_px * (1.0 + focal_err_pct / 100.0)
    true_intr.fy_px = intr.fy_px * (1.0 + focal_err_pct / 100.0)

    # Static reflection spots (repeat across multiple frames -> test whether reflections pass confirmation)
    refl_spots = [(11.0 + i * 5.0, 12.0 + i * 4.0) for i in range(n_repeated_reflections)]

    dets: List[FrameDetection] = []
    margin = 12.0
    for pose in true_poses:
        fid = pose["frame_id"]
        for gt in known_faults:
            # Effective AGL reduced by panel height + terrain slope along East
            z_ground = panel_elev_m + (gt["east_m"] - 17.5) * math.tan(math.radians(terrain_slope_deg))
            eff_agl = max(5.0, pose["agl_m"] - z_ground)
            uv = project_enu_to_pixel(
                gt["east_m"], gt["north_m"], pose["east_m"], pose["north_m"], eff_agl,
                pose["yaw_deg"], pose["gimbal_pitch_deg"], pose["gimbal_roll_deg"], true_intr,
            )
            if uv is None:
                continue
            u, v = uv
            # Apply radial lens distortion k1
            if radial_k1 != 0.0:
                xn = (u - true_intr.cx_px) / true_intr.fx_px
                yn = (v - true_intr.cy_px) / true_intr.fy_px
                r2 = xn * xn + yn * yn
                u = true_intr.cx_px + true_intr.fx_px * xn * (1.0 + radial_k1 * r2)
                v = true_intr.cy_px + true_intr.fy_px * yn * (1.0 + radial_k1 * r2)
            if margin <= u <= (intr.width_px - margin) and margin <= v <= (intr.height_px - margin):
                if rng.random() < recall_prob:
                    un, vn = u + float(rng.normal(0, 2.0)), v + float(rng.normal(0, 2.0))
                    dets.append(FrameDetection(fid, gt["class_name"], 0.75, (un - 10, vn - 10, un + 10, vn + 10)))

        # Repeated reflection false alarms (visible in 60% of frames covering that spot)
        for rx, ry in refl_spots:
            uv_r = project_enu_to_pixel(
                rx, ry, pose["east_m"], pose["north_m"], pose["agl_m"],
                pose["yaw_deg"], pose["gimbal_pitch_deg"], pose["gimbal_roll_deg"], true_intr,
            )
            if uv_r and margin <= uv_r[0] <= (intr.width_px - margin) and margin <= uv_r[1] <= (intr.height_px - margin):
                if rng.random() < 0.60:
                    dets.append(FrameDetection(fid, "SingleHotSpot", 0.55, (uv_r[0] - 8, uv_r[1] - 8, uv_r[0] + 8, uv_r[1] + 8)))

    proj, (olat, olon) = project_detections(dets, perturbed_tel, intr, origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON)
    defects = cluster_and_confirm_defects(proj, olat, olon, intr, rem, layout_panels=layout_panels)
    m = score_defects_against_gt(defects, known_faults, n_panels=len(panels), match_radius_m=2.5)
    m["scenario"] = name
    return m


def main():
    intr = load_sensor_config()
    rem = load_remediation_rules()
    out_dir = ROOT / "reports" / "sim_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    panels, known_faults, _ = build_synthetic_farm_layout(out_dir / "layout.json")
    layout_panels = load_layout_panels(out_dir / "layout.json", ORIGIN_LAT, ORIGIN_LON)

    scenarios = [
        ("0_nominal_baseline_no_mismatch", {}),
        ("1_focal_err_3pct_plus_distortion", {"focal_err_pct": 3.0, "radial_k1": -0.12}),
        ("2_gimbal_angle_bias_1.5deg", {"gimbal_bias_deg": 1.5}),
        ("3_timestamp_offset_150ms", {"time_offset_s": 0.15}),
        ("4_altitude_error_plus_1.0m", {"agl_err_m": 1.0}),
        ("5_terrain_slope_5deg_plus_1m_panel", {"terrain_slope_deg": 5.0, "panel_elev_m": 1.0}),
        ("6_repeated_3_reflections_plus_misses", {"recall_prob": 0.65, "n_repeated_reflections": 3}),
        ("7_combined_all_errors", {
            "focal_err_pct": 3.0, "radial_k1": -0.12, "gimbal_bias_deg": 1.5,
            "time_offset_s": 0.15, "agl_err_m": 1.0, "terrain_slope_deg": 5.0,
            "panel_elev_m": 1.0, "recall_prob": 0.70, "n_repeated_reflections": 3,
        }),
    ]

    rows = [run_mismatched_scenario(name, panels, known_faults, layout_panels, intr, rem, **kw) for name, kw in scenarios]
    single_errors = sorted(rows[1:6], key=lambda r: -r["median_position_error_m"])

    print("=== PHASE 3B: NON-CIRCULAR LOCALIZATION SENSITIVITY TABLE ===")
    print(f"{'Scenario':38s} | {'Med Err (m)':>11s} | {'p90 Err (m)':>11s} | {'Recall':>6s} | {'FAs/100':>7s}")
    print("-" * 84)
    for r in rows:
        print(f"{r['scenario']:38s} | {r['median_position_error_m']:11.3f} | {r['p90_position_error_m']:11.3f} | {r['known_faults_found']:2d}/12  | {r['false_alarms_per_100_panels']:7.2f}")

    print(f"\nDominant single geometric error source: {single_errors[0]['scenario']} ({single_errors[0]['median_position_error_m']:.3f} m median error)")

    rep = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label": "Non-circular mismatched-error localization sensitivity study (simulation, not field validation)",
        "dominant_single_geometric_error": single_errors[0]["scenario"],
        "rows": rows,
    }
    (out_dir / "sensitivity_report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
