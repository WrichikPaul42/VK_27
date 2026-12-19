"""Task 3: Ground projection, cross-frame de-duplication, layout matching, and GIS export.

Coordinate & Telemetry Conventions:
- Local ENU frame (metres): +X = East, +Y = North, +Z = Up. Flat ground plane at Z = 0.
- Image pixels: (u, v) with u right [0, W], v down [0, H].
- yaw_deg: clockwise from true North (0=North, 90=East, 180=South, 270=West).
- gimbal_pitch_deg: -90.0 = nadir (straight down); -85.0 = pitched 5 deg forward along yaw.
- gimbal_roll_deg: 0.0 = level; positive rolls optical axis toward drone-right (+x_cam).

Assumptions & Expected Error Sources:
1. Flat ground plane at Z = 0 beneath drone AGL (sloped terrain introduces scale/offset bias).
2. Panel tilt parallax: raised PV modules (typically 0.5-2.0 m above ground, tilted 10-30 deg)
   shift apparent ground projection slightly off-nadir.
3. GNSS position bias & drift: consumer/non-RTK drone GNSS often carries 1-3 m systematic bias
   that does NOT average out across frames without a ground-control point or layout anchor.
4. Gimbal & IMU attitude error: 1-2 deg pitch/roll error at 18 m AGL produces ~0.3-0.6 m shift.
5. Uncalibrated pinhole intrinsics: C13 intrinsics are derived from spec (no lens distortion
   model yet; confirm HFOV/VFOV and distortion via checkerboard/thermal calibration).
"""
import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SENSOR_YAML = ROOT / "configs" / "sensor_c13.yaml"
DEFAULT_REMEDIATION_YAML = ROOT / "configs" / "remediation.yaml"

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = 2.0 * WGS84_F - WGS84_F * WGS84_F

CLAIM_BOUNDARY = (
    "Validated on public thermal data with leak-free splits; "
    "Skydroid C13 field validation, lens calibration, and cross-site generalization are pending."
)


@dataclass
class CameraIntrinsics:
    width_px: int
    height_px: int
    pixel_pitch_m: float
    focal_length_m: float
    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    hfov_deg_pinhole_approx: float
    vfov_deg_pinhole_approx: float
    calibration_status: str
    max_off_nadir_deg: float
    default_position_uncertainty_m: float
    cluster_radius_m: float
    min_confirm_frames: int
    min_confirm_span_s: float


@dataclass
class FrameTelemetry:
    frame_id: str
    timestamp_s: float
    lat: float
    lon: float
    agl_m: float
    yaw_deg: float = 0.0
    gimbal_pitch_deg: float = -90.0
    gimbal_roll_deg: float = 0.0
    gnss_uncertainty_m: Optional[float] = None


@dataclass
class FrameDetection:
    frame_id: str
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]


@dataclass
class ProjectedDetection:
    frame_id: str
    timestamp_s: float
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    u_px: float
    v_px: float
    east_m: float
    north_m: float
    lat: float
    lon: float
    agl_m: float
    off_nadir_deg: float
    gnss_uncertainty_m: float


def load_sensor_config(sensor_yaml: Path = DEFAULT_SENSOR_YAML) -> CameraIntrinsics:
    cfg = yaml.safe_load(Path(sensor_yaml).read_text())
    th = cfg["thermal"]
    geo = cfg.get("georef_defaults", {})
    fx = float(th.get("fx_px", float(th["focal_length_m"]) / float(th["pixel_pitch_m"])))
    fy = float(th.get("fy_px", fx))
    w = int(th["width_px"])
    h = int(th["height_px"])
    return CameraIntrinsics(
        width_px=w,
        height_px=h,
        pixel_pitch_m=float(th["pixel_pitch_m"]),
        focal_length_m=float(th["focal_length_m"]),
        fx_px=fx,
        fy_px=fy,
        cx_px=float(th.get("cx_px", w / 2.0)),
        cy_px=float(th.get("cy_px", h / 2.0)),
        hfov_deg_pinhole_approx=float(th["hfov_deg_pinhole_approx"]),
        vfov_deg_pinhole_approx=float(th["vfov_deg_pinhole_approx"]),
        calibration_status=str(cfg.get("calibration_status", "uncalibrated_spec_only")),
        max_off_nadir_deg=float(geo.get("max_off_nadir_deg", 15.0)),
        default_position_uncertainty_m=float(geo.get("default_position_uncertainty_m", 1.5)),
        cluster_radius_m=float(geo.get("cluster_radius_m", 1.0)),
        min_confirm_frames=int(geo.get("min_confirm_frames", 2)),
        min_confirm_span_s=float(geo.get("min_confirm_span_s", 1.0)),
    )


def load_remediation_rules(remediation_yaml: Path = DEFAULT_REMEDIATION_YAML) -> dict:
    path = Path(remediation_yaml)
    if not path.exists():
        raise FileNotFoundError(f"Remediation YAML not found: {path}")
    return yaml.safe_load(path.read_text())


def _wgs84_meters_per_deg(origin_lat: float) -> Tuple[float, float]:
    phi = math.radians(origin_lat)
    sin_phi = math.sin(phi)
    w = math.sqrt(1.0 - WGS84_E2 * sin_phi * sin_phi)
    r_n = WGS84_A / w
    r_m = WGS84_A * (1.0 - WGS84_E2) / (w ** 3)
    m_per_deg_lat = (math.pi / 180.0) * r_m
    m_per_deg_lon = (math.pi / 180.0) * r_n * math.cos(phi)
    return m_per_deg_lat, m_per_deg_lon


def latlon_to_enu(lat: float, lon: float, origin_lat: float, origin_lon: float) -> Tuple[float, float]:
    m_lat, m_lon = _wgs84_meters_per_deg(origin_lat)
    east_m = (lon - origin_lon) * m_lon
    north_m = (lat - origin_lat) * m_lat
    return float(east_m), float(north_m)


def enu_to_latlon(east_m: float, north_m: float, origin_lat: float, origin_lon: float) -> Tuple[float, float]:
    m_lat, m_lon = _wgs84_meters_per_deg(origin_lat)
    lat = origin_lat + north_m / m_lat
    lon = origin_lon + east_m / m_lon
    return float(lat), float(lon)


def camera_to_enu_matrix(yaw_deg: float, gimbal_pitch_deg: float = -90.0, gimbal_roll_deg: float = 0.0) -> np.ndarray:
    """Build exact 3x3 right-handed rotation matrix from optical camera frame to local ENU.

    At yaw=0, pitch=-90 (nadir), roll=0:
      +x_cam (u right) -> +East
      +y_cam (v down)  -> -North (South)
      +z_cam (optical) -> -Up (Down)
    """
    psi = math.radians(yaw_deg)
    theta = math.radians(gimbal_pitch_deg + 90.0)  # +theta pitches optical axis forward along drone yaw
    phi = math.radians(gimbal_roll_deg)            # +phi rolls optical axis toward drone right

    r_nadir = np.array([
        [math.cos(psi), -math.sin(psi), 0.0],
        [-math.sin(psi), -math.cos(psi), 0.0],
        [0.0, 0.0, -1.0],
    ], dtype=np.float64)

    r_pitch = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(theta), -math.sin(theta)],
        [0.0, math.sin(theta), math.cos(theta)],
    ], dtype=np.float64)

    r_roll = np.array([
        [math.cos(phi), 0.0, math.sin(phi)],
        [0.0, 1.0, 0.0],
        [-math.sin(phi), 0.0, math.cos(phi)],
    ], dtype=np.float64)

    return r_nadir @ r_pitch @ r_roll


def compute_off_nadir_deg(rot_cam_to_enu: np.ndarray) -> float:
    optical_z_enu = rot_cam_to_enu[:, 2]
    cos_ang = float(np.clip(-optical_z_enu[2], -1.0, 1.0))
    return math.degrees(math.acos(cos_ang))


def project_pixel_nadir(
    u_px: float,
    v_px: float,
    drone_east_m: float,
    drone_north_m: float,
    agl_m: float,
    yaw_deg: float,
    intrinsics: CameraIntrinsics,
) -> Tuple[float, float]:
    """Closed-form nadir ground projection (gimbal_pitch_deg = -90, gimbal_roll_deg = 0)."""
    if agl_m <= 0.0:
        raise ValueError(f"agl_m must be positive, got {agl_m}")
    x_cam = (u_px - intrinsics.cx_px) / intrinsics.fx_px * agl_m
    y_cam = (v_px - intrinsics.cy_px) / intrinsics.fy_px * agl_m
    psi = math.radians(yaw_deg)
    east_m = drone_east_m + math.cos(psi) * x_cam - math.sin(psi) * y_cam
    north_m = drone_north_m - math.sin(psi) * x_cam - math.cos(psi) * y_cam
    return float(east_m), float(north_m)


def project_pixel_to_enu(
    u_px: float,
    v_px: float,
    drone_east_m: float,
    drone_north_m: float,
    agl_m: float,
    yaw_deg: float,
    gimbal_pitch_deg: float,
    gimbal_roll_deg: float,
    intrinsics: CameraIntrinsics,
    enforce_tilt_limit: bool = True,
) -> Tuple[float, float, float]:
    """Project image pixel (u_px, v_px) onto flat ground plane Z = 0 in local ENU metres.

    Returns (east_m, north_m, off_nadir_deg).
    """
    if agl_m <= 0.0:
        raise ValueError(f"agl_m must be positive, got {agl_m}")

    is_nadir = abs(gimbal_pitch_deg + 90.0) < 1e-9 and abs(gimbal_roll_deg) < 1e-9
    if is_nadir:
        e_m, n_m = project_pixel_nadir(u_px, v_px, drone_east_m, drone_north_m, agl_m, yaw_deg, intrinsics)
        return e_m, n_m, 0.0

    rot = camera_to_enu_matrix(yaw_deg, gimbal_pitch_deg, gimbal_roll_deg)
    off_nadir = compute_off_nadir_deg(rot)
    if enforce_tilt_limit and off_nadir > intrinsics.max_off_nadir_deg + 1e-6:
        raise ValueError(
            f"Off-nadir tilt {off_nadir:.2f} deg exceeds configured flat-plane limit "
            f"{intrinsics.max_off_nadir_deg:.1f} deg."
        )

    ray_cam = np.array([
        (u_px - intrinsics.cx_px) / intrinsics.fx_px,
        (v_px - intrinsics.cy_px) / intrinsics.fy_px,
        1.0,
    ], dtype=np.float64)
    ray_enu = rot @ ray_cam
    if ray_enu[2] >= -1e-6:
        raise ValueError(f"Pixel ray ({u_px}, {v_px}) does not intersect ground plane (vz={ray_enu[2]:.6f}).")

    t = -agl_m / ray_enu[2]
    east_m = drone_east_m + t * ray_enu[0]
    north_m = drone_north_m + t * ray_enu[1]
    return float(east_m), float(north_m), float(off_nadir)


def project_enu_to_pixel(
    east_m: float,
    north_m: float,
    drone_east_m: float,
    drone_north_m: float,
    agl_m: float,
    yaw_deg: float,
    gimbal_pitch_deg: float,
    gimbal_roll_deg: float,
    intrinsics: CameraIntrinsics,
) -> Optional[Tuple[float, float]]:
    """Exact inverse projection: map ground ENU (east_m, north_m, Z=0) back to pixel (u, v)."""
    rot = camera_to_enu_matrix(yaw_deg, gimbal_pitch_deg, gimbal_roll_deg)
    rel_enu = np.array([east_m - drone_east_m, north_m - drone_north_m, -agl_m], dtype=np.float64)
    p_cam = rot.T @ rel_enu
    if p_cam[2] <= 1e-6:
        return None
    u_px = intrinsics.cx_px + intrinsics.fx_px * (p_cam[0] / p_cam[2])
    v_px = intrinsics.cy_px + intrinsics.fy_px * (p_cam[1] / p_cam[2])
    return float(u_px), float(v_px)


def project_detections(
    detections: List[FrameDetection],
    telemetry_by_frame: Dict[str, FrameTelemetry],
    intrinsics: CameraIntrinsics,
    origin_lat: Optional[float] = None,
    origin_lon: Optional[float] = None,
    anchor_offset_enu: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[List[ProjectedDetection], Tuple[float, float]]:
    """Project all per-frame detections onto local ENU ground plane and WGS84 lat/lon."""
    if not telemetry_by_frame:
        if origin_lat is None or origin_lon is None:
            origin_lat, origin_lon = 0.0, 0.0
        return [], (float(origin_lat), float(origin_lon))

    if origin_lat is None or origin_lon is None:
        first_tel = min(telemetry_by_frame.values(), key=lambda t: t.timestamp_s)
        origin_lat, origin_lon = first_tel.lat, first_tel.lon

    anc_e, anc_n = float(anchor_offset_enu[0]), float(anchor_offset_enu[1])
    projected: List[ProjectedDetection] = []

    for det in detections:
        if det.frame_id not in telemetry_by_frame:
            raise KeyError(f"Telemetry missing for frame_id={det.frame_id}")
        tel = telemetry_by_frame[det.frame_id]
        x1, y1, x2, y2 = det.bbox_xyxy
        u_c = 0.5 * (x1 + x2)
        v_c = 0.5 * (y1 + y2)

        drone_e, drone_n = latlon_to_enu(tel.lat, tel.lon, origin_lat, origin_lon)
        g_e, g_n, off_nadir = project_pixel_to_enu(
            u_c, v_c, drone_e, drone_n, tel.agl_m,
            tel.yaw_deg, tel.gimbal_pitch_deg, tel.gimbal_roll_deg,
            intrinsics=intrinsics,
        )
        g_e += anc_e
        g_n += anc_n
        g_lat, g_lon = enu_to_latlon(g_e, g_n, origin_lat, origin_lon)
        gnss_unc = (
            float(tel.gnss_uncertainty_m)
            if tel.gnss_uncertainty_m is not None
            else intrinsics.default_position_uncertainty_m
        )

        projected.append(ProjectedDetection(
            frame_id=det.frame_id,
            timestamp_s=float(tel.timestamp_s),
            class_name=det.class_name,
            confidence=float(det.confidence),
            bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
            u_px=float(u_c),
            v_px=float(v_c),
            east_m=g_e,
            north_m=g_n,
            lat=g_lat,
            lon=g_lon,
            agl_m=float(tel.agl_m),
            off_nadir_deg=off_nadir,
            gnss_uncertainty_m=gnss_unc,
        ))
    return projected, (float(origin_lat), float(origin_lon))


def _point_in_polygon(px: float, py: float, poly: List[Tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersects = ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi)
        if intersects:
            inside = not inside
        j = i
    return inside


def load_layout_panels(layout_path: Optional[Path], origin_lat: float, origin_lon: float) -> Optional[List[dict]]:
    """Load optional panel layout JSON (supports polygon_enu, center_enu, polygon_latlon, center_latlon)."""
    if layout_path is None:
        return None
    p = Path(layout_path)
    if not p.exists():
        return None

    raw = json.loads(p.read_text())
    entries = raw.get("panels", raw.get("features", [])) if isinstance(raw, dict) else raw
    panels = []
    for idx, item in enumerate(entries):
        if item.get("type") == "Feature":
            props = item.get("properties", {})
            pid = str(props.get("panel_id", f"PANEL_{idx:04d}"))
            geom = item.get("geometry", {})
            if geom.get("type") == "Polygon":
                ring = geom["coordinates"][0]
                poly_enu = [latlon_to_enu(float(pt[1]), float(pt[0]), origin_lat, origin_lon) for pt in ring]
                ce = float(np.mean([pt[0] for pt in poly_enu]))
                cn = float(np.mean([pt[1] for pt in poly_enu]))
                panels.append({"panel_id": pid, "center_enu": (ce, cn), "polygon_enu": poly_enu})
            elif geom.get("type") == "Point":
                lon_p, lat_p = float(geom["coordinates"][0]), float(geom["coordinates"][1])
                ce, cn = latlon_to_enu(lat_p, lon_p, origin_lat, origin_lon)
                panels.append({"panel_id": pid, "center_enu": (ce, cn), "polygon_enu": None})
            continue

        pid = str(item.get("panel_id", f"PANEL_{idx:04d}"))
        poly_enu = None
        center_enu = None
        if "polygon_enu" in item and item["polygon_enu"]:
            poly_enu = [(float(pt[0]), float(pt[1])) for pt in item["polygon_enu"]]
        elif "polygon_latlon" in item and item["polygon_latlon"]:
            poly_enu = [latlon_to_enu(float(pt[0]), float(pt[1]), origin_lat, origin_lon) for pt in item["polygon_latlon"]]

        if "center_enu" in item and item["center_enu"] is not None:
            center_enu = (float(item["center_enu"][0]), float(item["center_enu"][1]))
        elif "center_latlon" in item and item["center_latlon"] is not None:
            center_enu = latlon_to_enu(float(item["center_latlon"][0]), float(item["center_latlon"][1]), origin_lat, origin_lon)
        elif poly_enu is not None:
            center_enu = (float(np.mean([pt[0] for pt in poly_enu])), float(np.mean([pt[1] for pt in poly_enu])))

        if center_enu is not None:
            panels.append({"panel_id": pid, "center_enu": center_enu, "polygon_enu": poly_enu})
    return panels


def match_panel(east_m: float, north_m: float, panels: Optional[List[dict]]) -> Tuple[Optional[str], Optional[float], str]:
    if panels is None:
        return None, None, "no layout file, panel ID unavailable"
    if len(panels) == 0:
        return None, None, "layout file empty, panel ID unavailable"

    # First check polygon containment
    for pnl in panels:
        if pnl["polygon_enu"] and _point_in_polygon(east_m, north_m, pnl["polygon_enu"]):
            return pnl["panel_id"], 0.0, "matched_inside_polygon"

    # Otherwise nearest panel center
    best_pid, best_dist = None, float("inf")
    for pnl in panels:
        ce, cn = pnl["center_enu"]
        d = math.hypot(east_m - ce, north_m - cn)
        if d < best_dist:
            best_dist = d
            best_pid = pnl["panel_id"]
    return best_pid, round(best_dist, 3), "matched_nearest_panel"


def cluster_and_confirm_defects(
    projected: List[ProjectedDetection],
    origin_lat: float,
    origin_lon: float,
    intrinsics: CameraIntrinsics,
    remediation_cfg: dict,
    cluster_radius_m: Optional[float] = None,
    min_confirm_frames: Optional[int] = None,
    min_confirm_span_s: Optional[float] = None,
    layout_panels: Optional[List[dict]] = None,
) -> List[dict]:
    """Cluster same-class projected detections within radius and apply N-frame / T-second confirmation."""
    rad = intrinsics.cluster_radius_m if cluster_radius_m is None else float(cluster_radius_m)
    min_frames = intrinsics.min_confirm_frames if min_confirm_frames is None else int(min_confirm_frames)
    min_span = intrinsics.min_confirm_span_s if min_confirm_span_s is None else float(min_confirm_span_s)

    rem_classes = remediation_cfg["classes"]
    # Greedy centroid clustering per class (prevents single-linkage chaining)
    ordered = sorted(projected, key=lambda d: (d.timestamp_s, -d.confidence))
    clusters: List[dict] = []

    for det in ordered:
        if det.class_name not in rem_classes:
            raise KeyError(
                f"Unknown fault class '{det.class_name}' not found in remediation.yaml "
                f"(fail-loudly policy: no silent keyword fallback)."
            )
        best_cl = None
        best_dist = float("inf")
        for cl in clusters:
            if cl["class_name"] != det.class_name:
                continue
            d = math.hypot(det.east_m - cl["cx"], det.north_m - cl["cy"])
            if d <= rad and d < best_dist:
                best_dist = d
                best_cl = cl
        if best_cl is None:
            clusters.append({
                "class_name": det.class_name,
                "members": [det],
                "cx": det.east_m,
                "cy": det.north_m,
            })
        else:
            best_cl["members"].append(det)
            n_m = len(best_cl["members"])
            best_cl["cx"] = sum(m.east_m for m in best_cl["members"]) / n_m
            best_cl["cy"] = sum(m.north_m for m in best_cl["members"]) / n_m

    defects = []
    for idx, cl in enumerate(clusters, 1):
        members: List[ProjectedDetection] = cl["members"]
        cname = cl["class_name"]
        rule = rem_classes[cname]

        distinct_frames = sorted({m.frame_id for m in members})
        n_frames = len(distinct_frames)
        ts_vals = [m.timestamp_s for m in members]
        span_s = max(ts_vals) - min(ts_vals)
        is_confirmed = (n_frames >= min_frames) and (span_s >= min_span)
        status = "confirmed" if is_confirmed else "unconfirmed, needs re-survey"

        # Confidence-weighted centroid
        weights = np.array([max(m.confidence, 1e-3) for m in members], dtype=np.float64)
        es = np.array([m.east_m for m in members], dtype=np.float64)
        ns = np.array([m.north_m for m in members], dtype=np.float64)
        cent_e = float(np.average(es, weights=weights))
        cent_n = float(np.average(ns, weights=weights))
        cent_lat, cent_lon = enu_to_latlon(cent_e, cent_n, origin_lat, origin_lon)

        # Position uncertainty: GNSS systematic uncertainty does NOT average down with frames;
        # random per-frame attitude (~1.5 deg) & cluster scatter shrink by sqrt(n_frames).
        gnss_sigma = float(np.mean([m.gnss_uncertainty_m for m in members]))
        mean_agl = float(np.mean([m.agl_m for m in members]))
        att_sigma = mean_agl * math.tan(math.radians(1.5))
        scatter_sigma = float(np.sqrt(np.mean((es - cent_e) ** 2 + (ns - cent_n) ** 2))) if len(members) > 1 else 0.0
        pos_unc_m = math.sqrt(gnss_sigma ** 2 + (att_sigma ** 2 + scatter_sigma ** 2) / max(n_frames, 1))

        panel_id, panel_dist_m, layout_status = match_panel(cent_e, cent_n, layout_panels)

        suggested_action = rule["suggested_action"]
        priority = rule["priority"]
        if not is_confirmed:
            priority = "Review"
            suggested_action = (
                f"{remediation_cfg['policy_banner']}: Unconfirmed single/brief detection "
                f"({n_frames} frame(s), {span_s:.2f}s span) — needs re-survey or manual review before field action."
            )

        defects.append({
            "defect_id": f"DEF_{idx:04d}",
            "status": status,
            "class_name": cname,
            "priority": priority,
            "suggested_action": suggested_action,
            "supporting_frames": n_frames,
            "total_detections": len(members),
            "first_seen_s": round(float(min(ts_vals)), 3),
            "last_seen_s": round(float(max(ts_vals)), 3),
            "time_span_s": round(float(span_s), 3),
            "mean_confidence": round(float(np.mean([m.confidence for m in members])), 4),
            "max_confidence": round(float(np.max([m.confidence for m in members])), 4),
            "lat": round(cent_lat, 7),
            "lon": round(cent_lon, 7),
            "east_m": round(cent_e, 4),
            "north_m": round(cent_n, 4),
            "estimated_position_uncertainty_m": round(pos_unc_m, 3),
            "panel_id": panel_id,
            "panel_distance_m": panel_dist_m,
            "layout_status": layout_status,
            "claim_boundary": CLAIM_BOUNDARY,
        })

    # Sort confirmed high-priority defects first
    prio_rank = {"High": 0, "Medium": 1, "Low": 2, "Review": 3}
    defects.sort(key=lambda d: (0 if d["status"] == "confirmed" else 1, prio_rank.get(d["priority"], 4), -d["mean_confidence"]))
    for idx, d in enumerate(defects, 1):
        d["defect_id"] = f"DEF_{idx:04d}"
    return defects


def export_defects(defects: List[dict], out_dir: Path, extra_metadata: Optional[dict] = None) -> Tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cols = [
        "defect_id", "status", "class_name", "priority", "suggested_action",
        "supporting_frames", "total_detections", "first_seen_s", "last_seen_s", "time_span_s",
        "mean_confidence", "max_confidence", "lat", "lon", "east_m", "north_m",
        "estimated_position_uncertainty_m", "panel_id", "panel_distance_m", "layout_status", "claim_boundary",
    ]
    csv_path = out_dir / "defects.csv"
    df = pd.DataFrame(defects, columns=cols)
    df.to_csv(csv_path, index=False)

    features = []
    for d in defects:
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [d["lon"], d["lat"]],
            },
            "properties": {k: d[k] for k in cols},
        })

    geojson_obj = {
        "type": "FeatureCollection",
        "metadata": {
            "claim_boundary": CLAIM_BOUNDARY,
            "n_total_defects": len(defects),
            "n_confirmed": sum(1 for d in defects if d["status"] == "confirmed"),
            "n_unconfirmed": sum(1 for d in defects if d["status"] != "confirmed"),
            **(extra_metadata or {}),
        },
        "features": features,
    }
    geojson_path = out_dir / "defects.geojson"
    geojson_path.write_text(json.dumps(geojson_obj, indent=2))
    return csv_path, geojson_path


def run_self_test():
    intr = load_sensor_config()
    rem = load_remediation_rules()
    print(
        f"Loaded C13 intrinsics ({intr.width_px}x{intr.height_px}, fx={intr.fx_px:.2f}, "
        f"HFOV={intr.hfov_deg_pinhole_approx} deg, status={intr.calibration_status})"
    )

    # 1. Exact round-trip check: nadir + off-nadir (10 deg pitch, 5 deg roll, 37 deg yaw)
    test_cases = [
        ("nadir", 0.0, -90.0, 0.0),
        ("off_nadir_10p_5r", 37.0, -80.0, 5.0),
    ]
    for name, yaw, pitch, roll in test_cases:
        u0, v0 = 415.5, 192.25
        e, n, tilt = project_pixel_to_enu(u0, v0, 10.0, -5.0, 18.0, yaw, pitch, roll, intr)
        uv_back = project_enu_to_pixel(e, n, 10.0, -5.0, 18.0, yaw, pitch, roll, intr)
        assert uv_back is not None
        err = math.hypot(uv_back[0] - u0, uv_back[1] - v0)
        assert err < 1e-6, f"Round-trip failed for {name}: err={err}"
        print(f"  Round-trip [{name:16s}]: tilt={tilt:5.2f} deg -> ENU=({e:6.3f}, {n:6.3f}) -> pixel_err={err:.2e} px")

    # 2. Cross-frame clustering & N-frame/T-second confirmation + export (without layout.json)
    origin_lat, origin_lon = 21.1458, 79.0882
    tel_map = {
        "f0": FrameTelemetry("f0", 0.0, origin_lat, origin_lon, 18.0, yaw_deg=0.0, gimbal_pitch_deg=-90.0),
        "f1": FrameTelemetry("f1", 1.5, origin_lat, origin_lon, 18.0, yaw_deg=0.0, gimbal_pitch_deg=-90.0),
    }
    dets = [
        FrameDetection("f0", "SingleHotSpot", 0.82, (310, 246, 330, 266)),
        FrameDetection("f1", "SingleHotSpot", 0.88, (318, 250, 338, 270)),  # ~0.2m away, 1.5s later -> confirmed
        FrameDetection("f0", "SingleDiode", 0.71, (100, 100, 120, 120)),    # single frame -> unconfirmed
    ]
    proj, (olat, olon) = project_detections(dets, tel_map, intr)
    defects = cluster_and_confirm_defects(proj, olat, olon, intr, rem, layout_panels=None)
    assert len(defects) == 2
    assert defects[0]["status"] == "confirmed" and defects[0]["supporting_frames"] == 2
    assert defects[1]["status"] == "unconfirmed, needs re-survey" and defects[1]["supporting_frames"] == 1
    assert defects[0]["layout_status"] == "no layout file, panel ID unavailable"

    out_dir = ROOT / "reports" / "georef_selftest"
    csv_p, gj_p = export_defects(defects, out_dir, extra_metadata={"mode": "georef_unit_self_test"})
    print(f"  Clustering & confirmation verified: {len(defects)} defects ({defects[0]['status']} / {defects[1]['status']})")
    print(f"  Exported self-test outputs to: {csv_p} and {gj_p}")


def main():
    ap = argparse.ArgumentParser(description="Georeferencing, clustering, and GIS export for thermal PV detections.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in geometry, clustering, and export self-test.")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        print("Import georef.py as a module or run with --self-test.")


if __name__ == "__main__":
    main()
