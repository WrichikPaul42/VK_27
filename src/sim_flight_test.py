"""Task 4: Simulated pipeline integration test for georef.py (and optional val-mosaic smoke test).

LABEL: Simulated pipeline integration test, not field validation.

Protocol rules enforced (from PROTOCOL_ADDENDUM.md):
- `test` split images are NEVER touched.
- Primary Scored Test (Option B): procedural synthetic ground canvas (100 panels, 12 known faults,
  1 GCP anchor) with injected detections + realistic pixel/IMU noise + 1.4 m constant GNSS bias.
  Evaluates pre-registered Gates B1-B5 (unanchored vs GCP-anchored).
- Secondary Unscored Smoke Test (Option A): val-tile mosaic run through a real YOLO detector into
  georef.py; reported separately and excluded from pass/fail gates.
"""
import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from georef import (  # noqa: E402
    CameraIntrinsics,
    FrameDetection,
    FrameTelemetry,
    cluster_and_confirm_defects,
    enu_to_latlon,
    export_defects,
    latlon_to_enu,
    load_layout_panels,
    load_remediation_rules,
    load_sensor_config,
    project_detections,
    project_enu_to_pixel,
    project_pixel_to_enu,
)

ADDENDUM_PATH = ROOT / "PROTOCOL_ADDENDUM.md"
REPORTS_DIR = ROOT / "reports"
SIM_LABEL = "Simulated pipeline integration test, not field validation"

# Origin near Nagpur (arbitrary reference coordinates for local ENU <-> WGS84 conversion)
ORIGIN_LAT = 21.145800
ORIGIN_LON = 79.088200


def build_synthetic_farm_layout(out_layout_json: Path) -> Tuple[List[dict], List[dict], Tuple[float, float]]:
    """Build a 10x10 synthetic PV array (100 panels), 12 well-separated known faults, and 1 GCP."""
    panels = []
    mod_w_e = 2.27   # module length along East
    mod_h_n = 1.13   # module width along North
    pitch_e = 2.50
    pitch_n = 2.50
    start_e, start_n = 5.0, 5.0

    for row in range(10):
        for col in range(10):
            ce = start_e + col * pitch_e + 0.5 * mod_w_e
            cn = start_n + row * pitch_n + 0.5 * mod_h_n
            poly = [
                [round(ce - 0.5 * mod_w_e, 4), round(cn - 0.5 * mod_h_n, 4)],
                [round(ce + 0.5 * mod_w_e, 4), round(cn - 0.5 * mod_h_n, 4)],
                [round(ce + 0.5 * mod_w_e, 4), round(cn + 0.5 * mod_h_n, 4)],
                [round(ce - 0.5 * mod_w_e, 4), round(cn + 0.5 * mod_h_n, 4)],
            ]
            panels.append({
                "panel_id": f"R{row + 1:02d}_C{col + 1:02d}",
                "row": row + 1,
                "col": col + 1,
                "center_enu": [round(ce, 4), round(cn, 4)],
                "polygon_enu": poly,
            })

    out_layout_json.parent.mkdir(parents=True, exist_ok=True)
    out_layout_json.write_text(json.dumps({
        "label": SIM_LABEL,
        "origin_lat": ORIGIN_LAT,
        "origin_lon": ORIGIN_LON,
        "n_panels": len(panels),
        "panels": panels,
    }, indent=2))

    # 12 known faults spaced well apart (> 4.5 m pairwise) across the 10x10 grid
    fault_specs = [
        (0, 1, "SingleHotSpot"),
        (0, 5, "SingleDiode"),
        (0, 8, "SingleByPassed"),
        (2, 3, "MultiHotSpot"),
        (3, 7, "MultiDiode"),
        (4, 1, "StringOpenCircuit"),
        (5, 4, "SingleHotSpot"),
        (5, 8, "MultiByPassed"),
        (7, 2, "SingleByPassed"),
        (7, 6, "MultiHotSpot"),
        (9, 1, "SingleDiode"),
        (9, 8, "SingleHotSpot"),
    ]
    panel_by_rc = {(p["row"] - 1, p["col"] - 1): p for p in panels}
    known_faults = []
    for idx, (r, c, cname) in enumerate(fault_specs, 1):
        p = panel_by_rc[(r, c)]
        ce, cn = p["center_enu"]
        # Slight deterministic offset within panel footprint
        fe = ce + (0.35 if idx % 2 == 0 else -0.35)
        fn = cn + (0.18 if idx % 3 == 0 else -0.18)
        flat, flon = enu_to_latlon(fe, fn, ORIGIN_LAT, ORIGIN_LON)
        known_faults.append({
            "gt_id": f"GT_{idx:02d}",
            "panel_id": p["panel_id"],
            "class_name": cname,
            "east_m": round(fe, 4),
            "north_m": round(fn, 4),
            "lat": round(flat, 7),
            "lon": round(flon, 7),
        })

    # Known ground-control point (thermal fiducial marker) near farm center
    gcp_enu = (17.5, 17.5)
    return panels, known_faults, gcp_enu


def render_synthetic_ground_canvas(
    panels: List[dict],
    known_faults: List[dict],
    gcp_enu: Tuple[float, float],
    canvas_m: float = 36.0,
    m_per_px: float = 0.025,
) -> Tuple[np.ndarray, float, float]:
    """Render procedural grayscale thermal ground canvas (0=cool ground, bright=hot spots)."""
    size_px = int(round(canvas_m / m_per_px))
    canvas = np.full((size_px, size_px), 65, dtype=np.uint8)

    def enu_to_canvas(e: float, n: float) -> Tuple[int, int]:
        x = int(round(e / m_per_px))
        y = int(round((canvas_m - n) / m_per_px))
        return x, y

    for p in panels:
        pts = np.array([enu_to_canvas(pt[0], pt[1]) for pt in p["polygon_enu"]], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], 115)
        cv2.polylines(canvas, [pts], True, 85, 2)

    for f in known_faults:
        fx, fy = enu_to_canvas(f["east_m"], f["north_m"])
        cv2.circle(canvas, (fx, fy), 9, 245, -1)
        cv2.circle(canvas, (fx, fy), 16, 185, 2)

    gx, gy = enu_to_canvas(gcp_enu[0], gcp_enu[1])
    cv2.drawMarker(canvas, (gx, gy), 255, markerType=cv2.MARKER_CROSS, markerSize=24, thickness=3)
    return canvas, canvas_m, m_per_px


def sample_camera_frame_from_canvas(
    canvas_gray: np.ndarray,
    canvas_m: float,
    m_per_px: float,
    drone_e: float,
    drone_n: float,
    agl_m: float,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    intr: CameraIntrinsics,
) -> np.ndarray:
    """Render a 640x512 simulated C13 camera frame by homography projection from the ground canvas."""
    h, w = intr.height_px, intr.width_px
    corners_uv = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    corners_canvas = []
    for u, v in corners_uv:
        ge, gn, _ = project_pixel_to_enu(float(u), float(v), drone_e, drone_n, agl_m, yaw_deg, pitch_deg, roll_deg, intr, enforce_tilt_limit=False)
        corners_canvas.append([ge / m_per_px, (canvas_m - gn) / m_per_px])
    src_pts = np.array(corners_canvas, dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_pts, corners_uv)
    return cv2.warpPerspective(canvas_gray, H, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=50)


def generate_lawnmower_trajectory(
    agl_m: float = 18.0,
    speed_mps: float = 3.5,
    hz: float = 10.0,
    gnss_bias_m: float = 1.4,
    seed: int = 42,
):
    """Simulate a 4-pass lawnmower survey over [5, 30] x [5, 30] m at 18 m AGL, 3.5 m/s, 10 Hz."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / hz
    step_m = speed_mps * dt

    # Constant GNSS bias vector of exact magnitude 1.40 m (1.12 m E, 0.84 m N)
    bias_e = gnss_bias_m * 0.8
    bias_n = gnss_bias_m * 0.6

    # 4 North-South passes covering E=[0, 36], N=[2, 33]
    pass_easts = [6.5, 14.0, 21.5, 29.0]
    n_min, n_max = 2.0, 33.0

    true_poses = []
    telemetry_map: Dict[str, FrameTelemetry] = {}
    t_s = 0.0
    frame_idx = 0

    for p_i, e_line in enumerate(pass_easts):
        northbound = (p_i % 2 == 0)
        yaw_nom = 0.0 if northbound else 180.0
        n_steps = int(math.floor((n_max - n_min) / step_m)) + 1
        n_vals = np.linspace(n_min, n_max, n_steps) if northbound else np.linspace(n_max, n_min, n_steps)

        for n_pos in n_vals:
            fid = f"F{frame_idx:04d}"
            # True physical attitude wobble (+/- 2 deg pitch/roll, +/- 1.5 deg yaw)
            true_pitch = -90.0 + float(rng.uniform(-2.0, 2.0))
            true_roll = float(rng.uniform(-2.0, 2.0))
            true_yaw = (yaw_nom + float(rng.uniform(-1.5, 1.5))) % 360.0

            # Telemetry measurements: constant 1.4 m GNSS bias + small random GNSS/IMU noise
            meas_e = float(e_line) + bias_e + float(rng.normal(0.0, 0.08))
            meas_n = float(n_pos) + bias_n + float(rng.normal(0.0, 0.08))
            meas_lat, meas_lon = enu_to_latlon(meas_e, meas_n, ORIGIN_LAT, ORIGIN_LON)

            meas_pitch = float(np.clip(true_pitch + rng.normal(0.0, 0.45), -104.0, -76.0))
            meas_roll = float(np.clip(true_roll + rng.normal(0.0, 0.45), -14.0, 14.0))
            meas_yaw = (true_yaw + float(rng.normal(0.0, 0.50))) % 360.0

            true_poses.append({
                "frame_id": fid,
                "timestamp_s": round(t_s, 3),
                "east_m": float(e_line),
                "north_m": float(n_pos),
                "agl_m": agl_m,
                "yaw_deg": true_yaw,
                "gimbal_pitch_deg": true_pitch,
                "gimbal_roll_deg": true_roll,
            })
            telemetry_map[fid] = FrameTelemetry(
                frame_id=fid,
                timestamp_s=round(t_s, 3),
                lat=meas_lat,
                lon=meas_lon,
                agl_m=agl_m,
                yaw_deg=meas_yaw,
                gimbal_pitch_deg=meas_pitch,
                gimbal_roll_deg=meas_roll,
                gnss_uncertainty_m=gnss_bias_m,
            )
            t_s += dt
            frame_idx += 1

        # 2.0 s turn-around gap between passes
        t_s += 2.0

    return true_poses, telemetry_map, (bias_e, bias_n)


def score_defects_against_gt(
    defects: List[dict],
    known_faults: List[dict],
    n_panels: int,
    match_radius_m: float = 2.5,
) -> dict:
    """Match confirmed defects to the 12 known ground-truth faults and compute errors/duplicates/FAs."""
    confirmed = [d for d in defects if d["status"] == "confirmed"]
    unconfirmed = [d for d in defects if d["status"] != "confirmed"]

    matches_per_gt = {gt["gt_id"]: [] for gt in known_faults}
    false_alarms = []

    for d in confirmed:
        best_gt = None
        best_dist = float("inf")
        for gt in known_faults:
            if gt["class_name"] != d["class_name"]:
                continue
            dist = math.hypot(d["east_m"] - gt["east_m"], d["north_m"] - gt["north_m"])
            if dist <= match_radius_m and dist < best_dist:
                best_dist = dist
                best_gt = gt
        if best_gt is not None:
            matches_per_gt[best_gt["gt_id"]].append((d["defect_id"], best_dist))
        else:
            false_alarms.append(d)

    found_gt = 0
    duplicate_clusters = 0
    best_errors = []
    for gt in known_faults:
        hits = matches_per_gt[gt["gt_id"]]
        if hits:
            found_gt += 1
            hits.sort(key=lambda x: x[1])
            best_errors.append(hits[0][1])
            if len(hits) > 1:
                duplicate_clusters += (len(hits) - 1)

    med_err = float(np.median(best_errors)) if best_errors else float("nan")
    p90_err = float(np.percentile(best_errors, 90)) if best_errors else float("nan")
    max_err = float(np.max(best_errors)) if best_errors else float("nan")
    fa_per_100 = 100.0 * len(false_alarms) / max(n_panels, 1)

    return {
        "n_known_faults": len(known_faults),
        "n_confirmed_total": len(confirmed),
        "n_unconfirmed_total": len(unconfirmed),
        "known_faults_found": found_gt,
        "recall": round(found_gt / max(len(known_faults), 1), 4),
        "duplicate_confirmed_clusters": duplicate_clusters,
        "confirmed_false_alarms": len(false_alarms),
        "false_alarms_per_100_panels": round(fa_per_100, 3),
        "median_position_error_m": round(med_err, 4),
        "p90_position_error_m": round(p90_err, 4),
        "max_position_error_m": round(max_err, 4),
    }


def save_flight_map(
    panels: List[dict],
    known_faults: List[dict],
    gcp_enu: Tuple[float, float],
    true_poses: List[dict],
    defects_unanchored: List[dict],
    defects_anchored: List[dict],
    out_png: Path,
):
    fig, ax = plt.subplots(figsize=(9.5, 9.0))
    for p in panels:
        poly = np.array(p["polygon_enu"] + [p["polygon_enu"][0]])
        ax.plot(poly[:, 0], poly[:, 1], color="#cbd5e1", linewidth=0.7)

    # Drone flight track
    te = [p["east_m"] for p in true_poses]
    tn = [p["north_m"] for p in true_poses]
    ax.plot(te, tn, color="#94a3b8", linestyle="--", linewidth=1.0, label="Simulated 18m AGL track")

    # Known faults & GCP
    ax.scatter([f["east_m"] for f in known_faults], [f["north_m"] for f in known_faults],
               c="#16a34a", marker="o", s=90, zorder=4, label="12 Known Ground-Truth Faults")
    ax.scatter([gcp_enu[0]], [gcp_enu[1]], c="#0284c7", marker="P", s=130, zorder=5, label="GCP Anchor Marker")

    # Unanchored vs Anchored confirmed defects
    u_conf = [d for d in defects_unanchored if d["status"] == "confirmed"]
    a_conf = [d for d in defects_anchored if d["status"] == "confirmed"]
    ax.scatter([d["east_m"] for d in u_conf], [d["north_m"] for d in u_conf],
               c="#ef4444", marker="x", s=70, zorder=5, label="Confirmed (Unanchored; 1.4m GNSS bias)")
    ax.scatter([d["east_m"] for d in a_conf], [d["north_m"] for d in a_conf],
               facecolors="none", edgecolors="#7c3aed", marker="s", s=110, linewidths=1.8, zorder=6,
               label="Confirmed (GCP-Anchored)")

    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title(f"Option B Flight Map — {SIM_LABEL}", fontsize=10.5)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.close(fig)


def run_option_b_scored_test(seed: int = 42) -> dict:
    """Primary Scored Test (Option B): procedural synthetic array + injected noisy detections."""
    print(f"=== OPTION B (PRIMARY SCORED TEST) — {SIM_LABEL} ===", flush=True)
    intr = load_sensor_config()
    rem = load_remediation_rules()
    rng = np.random.default_rng(seed)

    out_dir = REPORTS_DIR / "sim_flight_option_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    layout_json = out_dir / "synthetic_layout.json"

    panels, known_faults, gcp_enu = build_synthetic_farm_layout(layout_json)
    layout_panels = load_layout_panels(layout_json, ORIGIN_LAT, ORIGIN_LON)
    canvas_gray, canvas_m, m_per_px = render_synthetic_ground_canvas(panels, known_faults, gcp_enu)
    true_poses, telemetry_map, (true_bias_e, true_bias_n) = generate_lawnmower_trajectory(
        agl_m=18.0, speed_mps=3.5, hz=10.0, gnss_bias_m=1.4, seed=seed
    )

    # Save 3 rendered C13 sample frames from the procedural canvas for visual verification
    sample_dir = out_dir / "sample_frames"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for sp_idx in [20, 120, 240]:
        if sp_idx < len(true_poses):
            p = true_poses[sp_idx]
            fr = sample_camera_frame_from_canvas(
                canvas_gray, canvas_m, m_per_px,
                p["east_m"], p["north_m"], p["agl_m"],
                p["yaw_deg"], p["gimbal_pitch_deg"], p["gimbal_roll_deg"], intr
            )
            cv2.imwrite(str(sample_dir / f"{p['frame_id']}_sim_c13.png"), fr)

    # Inject detections for visible faults (90% per-frame recall, sigma=2.0 px bbox noise)
    # plus GCP observations for realistic bias anchoring and 20 single-frame transient false alarms
    detections: List[FrameDetection] = []
    gcp_obs_errors_enu: List[Tuple[float, float]] = []
    margin = 12.0
    n_transient_fa = 20
    fa_frame_idxs = set(rng.choice(len(true_poses), size=min(n_transient_fa, len(true_poses)), replace=False).tolist())
    fa_classes = ["SingleHotSpot", "SingleDiode", "SingleByPassed"]

    for f_idx, pose in enumerate(true_poses):
        fid = pose["frame_id"]
        tel = telemetry_map[fid]

        # 1. Known fault detections
        for gt in known_faults:
            uv = project_enu_to_pixel(
                gt["east_m"], gt["north_m"],
                pose["east_m"], pose["north_m"], pose["agl_m"],
                pose["yaw_deg"], pose["gimbal_pitch_deg"], pose["gimbal_roll_deg"], intr,
            )
            if uv is None:
                continue
            u, v = uv
            if margin <= u <= (intr.width_px - margin) and margin <= v <= (intr.height_px - margin):
                if rng.random() < 0.90:
                    u_n = u + float(rng.normal(0.0, 2.0))
                    v_n = v + float(rng.normal(0.0, 2.0))
                    half = 10.0
                    conf = float(np.clip(rng.normal(0.76, 0.08), 0.40, 0.98))
                    detections.append(FrameDetection(
                        frame_id=fid,
                        class_name=gt["class_name"],
                        confidence=conf,
                        bbox_xyxy=(u_n - half, v_n - half, u_n + half, v_n + half),
                    ))

        # 2. GCP fiducial marker observation (for estimating GNSS bias honestly from telemetry)
        uv_gcp = project_enu_to_pixel(
            gcp_enu[0], gcp_enu[1],
            pose["east_m"], pose["north_m"], pose["agl_m"],
            pose["yaw_deg"], pose["gimbal_pitch_deg"], pose["gimbal_roll_deg"], intr,
        )
        if uv_gcp is not None and margin <= uv_gcp[0] <= (intr.width_px - margin) and margin <= uv_gcp[1] <= (intr.height_px - margin):
            ug = uv_gcp[0] + float(rng.normal(0.0, 1.5))
            vg = uv_gcp[1] + float(rng.normal(0.0, 1.5))
            tel_e, tel_n = latlon_to_enu(tel.lat, tel.lon, ORIGIN_LAT, ORIGIN_LON)
            proj_gcp_e, proj_gcp_n, _ = project_pixel_to_enu(
                ug, vg, tel_e, tel_n, tel.agl_m,
                tel.yaw_deg, tel.gimbal_pitch_deg, tel.gimbal_roll_deg, intr,
            )
            gcp_obs_errors_enu.append((proj_gcp_e - gcp_enu[0], proj_gcp_n - gcp_enu[1]))

        # 3. Single-frame transient false-alarm blip (tests N-frame / T-second filter)
        if f_idx in fa_frame_idxs:
            u_fa = float(rng.uniform(40, intr.width_px - 40))
            v_fa = float(rng.uniform(40, intr.height_px - 40))
            detections.append(FrameDetection(
                frame_id=fid,
                class_name=fa_classes[f_idx % len(fa_classes)],
                confidence=float(rng.uniform(0.45, 0.72)),
                bbox_xyxy=(u_fa - 8, v_fa - 8, u_fa + 8, v_fa + 8),
            ))

    assert len(gcp_obs_errors_enu) >= 5, f"Expected GCP observations, got {len(gcp_obs_errors_enu)}"
    est_bias_e = float(np.median([x[0] for x in gcp_obs_errors_enu]))
    est_bias_n = float(np.median([x[1] for x in gcp_obs_errors_enu]))
    est_bias_mag = math.hypot(est_bias_e, est_bias_n)

    # Pass 1: Unanchored (honest raw GNSS error)
    proj_unanc, (olat, olon) = project_detections(
        detections, telemetry_map, intr, origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON, anchor_offset_enu=(0.0, 0.0)
    )
    defects_unanc = cluster_and_confirm_defects(proj_unanc, olat, olon, intr, rem, layout_panels=layout_panels)
    export_defects(defects_unanc, out_dir / "unanchored", extra_metadata={"label": SIM_LABEL, "anchored": False})
    metrics_unanc = score_defects_against_gt(defects_unanc, known_faults, n_panels=len(panels), match_radius_m=3.0)

    # Pass 2: Anchored via GCP-estimated GNSS bias offset
    proj_anc, _ = project_detections(
        detections, telemetry_map, intr, origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON,
        anchor_offset_enu=(-est_bias_e, -est_bias_n),
    )
    defects_anc = cluster_and_confirm_defects(proj_anc, olat, olon, intr, rem, layout_panels=layout_panels)
    export_defects(defects_anc, out_dir / "anchored", extra_metadata={"label": SIM_LABEL, "anchored": True})
    metrics_anc = score_defects_against_gt(defects_anc, known_faults, n_panels=len(panels), match_radius_m=2.0)

    # Evaluate pre-registered PROTOCOL_ADDENDUM.md Pass/Fail Gates
    gates = {
        "Gate_B1_unanchored_median_within_0.90_to_1.90m": bool(0.90 <= metrics_unanc["median_position_error_m"] <= 1.90),
        "Gate_B2_anchored_median_lt_0.50m": bool(metrics_anc["median_position_error_m"] < 0.50),
        "Gate_B3_zero_duplicate_clusters_anchored": bool(metrics_anc["duplicate_confirmed_clusters"] == 0),
        "Gate_B4_confirmed_recall_ge_11_of_12": bool(metrics_anc["known_faults_found"] >= 11),
        "Gate_B5_false_alarms_lt_5_per_100_panels": bool(metrics_anc["false_alarms_per_100_panels"] < 5.0),
    }
    all_passed = all(gates.values())

    map_png = out_dir / "sim_flight_map.png"
    save_flight_map(panels, known_faults, gcp_enu, true_poses, defects_unanc, defects_anc, map_png)

    report = {
        "label": SIM_LABEL,
        "test_type": "Option_B_Primary_Scored_Integration_Test",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_split_touched": False,
        "flight_params": {
            "agl_m": 18.0,
            "speed_mps": 3.5,
            "telemetry_hz": 10.0,
            "n_frames": len(true_poses),
            "n_panels": len(panels),
            "n_known_faults": len(known_faults),
            "injected_gnss_bias_m": round(math.hypot(true_bias_e, true_bias_n), 4),
            "injected_gnss_bias_enu_m": [round(true_bias_e, 4), round(true_bias_n, 4)],
            "gcp_observations_used": len(gcp_obs_errors_enu),
            "gcp_estimated_bias_m": round(est_bias_mag, 4),
            "gcp_estimated_bias_enu_m": [round(est_bias_e, 4), round(est_bias_n, 4)],
            "total_injected_frame_detections": len(detections),
            "injected_transient_1frame_false_alarms": n_transient_fa,
        },
        "unanchored_results": metrics_unanc,
        "anchored_results": metrics_anc,
        "pre_registered_gates": gates,
        "overall_option_b_pass": all_passed,
        "artifacts": {
            "map_png": str(map_png),
            "layout_json": str(layout_json),
            "unanchored_defects_csv": str(out_dir / "unanchored" / "defects.csv"),
            "anchored_defects_csv": str(out_dir / "anchored" / "defects.csv"),
            "anchored_defects_geojson": str(out_dir / "anchored" / "defects.geojson"),
        },
    }
    out_json = out_dir / "sim_flight_report.json"
    out_json.write_text(json.dumps(report, indent=2))

    print(f"Frames simulated: {len(true_poses)} | Raw detections: {len(detections)} | GCP obs: {len(gcp_obs_errors_enu)}")
    print(f"True GNSS bias: {math.hypot(true_bias_e, true_bias_n):.3f} m | GCP-estimated bias: {est_bias_mag:.3f} m")
    print(
        f"Unanchored -> recall={metrics_unanc['known_faults_found']}/12 | "
        f"median_err={metrics_unanc['median_position_error_m']:.3f} m | p90_err={metrics_unanc['p90_position_error_m']:.3f} m | "
        f"dups={metrics_unanc['duplicate_confirmed_clusters']} | FAs/100={metrics_unanc['false_alarms_per_100_panels']:.2f}"
    )
    print(
        f"Anchored   -> recall={metrics_anc['known_faults_found']}/12 | "
        f"median_err={metrics_anc['median_position_error_m']:.3f} m | p90_err={metrics_anc['p90_position_error_m']:.3f} m | "
        f"dups={metrics_anc['duplicate_confirmed_clusters']} | FAs/100={metrics_anc['false_alarms_per_100_panels']:.2f}"
    )
    print("\n--- Pre-Registered Pass/Fail Gates (PROTOCOL_ADDENDUM.md) ---")
    for gname, gval in gates.items():
        print(f"  [{'PASS' if gval else 'FAIL'}] {gname}")
    print(f"OVERALL OPTION B RESULT: {'PASS' if all_passed else 'FAIL'} ({SIM_LABEL})")
    print(f"Saved report & map to: {out_json} and {map_png}")
    return report


def run_option_a_unscored_smoke_test(weights_path: Path, imgsz: int = 640, device: str = "0", conf_thr: float = 0.25) -> dict:
    """Secondary Unscored Smoke Test (Option A): val-tile mosaic through real YOLO -> georef.py.

    NEVER uses test images. Excluded from pass/fail gates (val recall is optimistic; mosaic seams distort results).
    """
    from ultralytics import YOLO

    print(f"\n=== OPTION A (UNSCORED END-TO-END SMOKE TEST) — {SIM_LABEL} ===", flush=True)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found for Option A smoke test: {weights_path}")

    val_dir = ROOT / "dataset_clean" / "val" / "images"
    val_imgs = sorted(p for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    assert len(val_imgs) >= 9, "Need at least 9 val images to build 3x3 mosaic."
    for p in val_imgs[:9]:
        assert "test" not in p.parts, f"Forbidden test path detected: {p}"

    # Build 3x3 val-tile mosaic (1920x1920 px covering 36x36 m at 0.01875 m/px)
    tile_sz = 640
    mosaic = np.zeros((tile_sz * 3, tile_sz * 3, 3), dtype=np.uint8)
    for idx, p in enumerate(val_imgs[:9]):
        r, c = divmod(idx, 3)
        im = cv2.resize(cv2.imread(str(p)), (tile_sz, tile_sz))
        mosaic[r * tile_sz:(r + 1) * tile_sz, c * tile_sz:(c + 1) * tile_sz] = im

    intr = load_sensor_config()
    rem = load_remediation_rules()
    model = YOLO(str(weights_path))
    canvas_m = 36.0
    m_per_px = canvas_m / float(mosaic.shape[0])

    # Short 2-pass flight (2 Hz sampling for fast integration smoke test)
    true_poses, telemetry_map, _ = generate_lawnmower_trajectory(agl_m=18.0, speed_mps=3.5, hz=2.0, gnss_bias_m=1.4, seed=99)
    dets: List[FrameDetection] = []
    for pose in true_poses:
        fid = pose["frame_id"]
        h, w = intr.height_px, intr.width_px
        corners_uv = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        src_pts = []
        for u, v in corners_uv:
            ge, gn, _ = project_pixel_to_enu(
                float(u), float(v), pose["east_m"], pose["north_m"], pose["agl_m"],
                pose["yaw_deg"], pose["gimbal_pitch_deg"], pose["gimbal_roll_deg"], intr, enforce_tilt_limit=False
            )
            src_pts.append([ge / m_per_px, (canvas_m - gn) / m_per_px])
        H = cv2.getPerspectiveTransform(np.array(src_pts, dtype=np.float32), corners_uv)
        frame_bgr = cv2.warpPerspective(mosaic, H, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(50, 50, 50))
        res = model.predict(frame_bgr, imgsz=imgsz, conf=conf_thr, iou=0.60, device=device, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            for box, cf, cid in zip(
                res.boxes.xyxy.cpu().numpy().tolist(),
                res.boxes.conf.cpu().numpy().tolist(),
                res.boxes.cls.cpu().numpy().astype(int).tolist(),
            ):
                dets.append(FrameDetection(fid, str(res.names[cid]), float(cf), tuple(box)))

    proj, (olat, olon) = project_detections(dets, telemetry_map, intr, origin_lat=ORIGIN_LAT, origin_lon=ORIGIN_LON)
    defects = cluster_and_confirm_defects(proj, olat, olon, intr, rem, layout_panels=None)
    out_dir = REPORTS_DIR / "sim_flight_option_a_smoke"
    export_defects(defects, out_dir, extra_metadata={
        "label": SIM_LABEL,
        "test_type": "Option_A_Unscored_Smoke_Test_Excluded_From_Pass_Gates",
        "caveat": "Val-tile mosaic only (never test); val recall is optimistic and mosaic seams distort detections.",
    })
    smoke_rep = {
        "label": SIM_LABEL,
        "test_type": "Option_A_Unscored_Smoke_Test_Excluded_From_Pass_Gates",
        "weights": str(weights_path),
        "test_split_touched": False,
        "frames_processed": len(true_poses),
        "raw_detector_hits": len(dets),
        "clustered_defects_total": len(defects),
        "confirmed_defects": sum(1 for d in defects if d["status"] == "confirmed"),
        "unconfirmed_defects": sum(1 for d in defects if d["status"] != "confirmed"),
        "out_dir": str(out_dir),
    }
    (out_dir / "smoke_test_report.json").write_text(json.dumps(smoke_rep, indent=2))
    print(json.dumps(smoke_rep, indent=2))
    return smoke_rep


def main():
    if not ADDENDUM_PATH.exists():
        raise FileNotFoundError(
            f"Missing {ADDENDUM_PATH}. PROTOCOL_ADDENDUM.md pass gates must be committed before running Task 4."
        )
    ap = argparse.ArgumentParser(description=f"Task 4: {SIM_LABEL}")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-option-a-smoke", action="store_true", help="Also run Option A unscored val-mosaic smoke test.")
    ap.add_argument("--weights", default=None, help="Trained YOLO weights for Option A smoke test.")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    rep_b = run_option_b_scored_test(seed=args.seed)
    if args.run_option_a_smoke:
        if not args.weights:
            raise ValueError("--weights is required when --run-option-a-smoke is set.")
        run_option_a_unscored_smoke_test(Path(args.weights), imgsz=args.imgsz, device=args.device, conf_thr=args.conf)
    if not rep_b["overall_option_b_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
