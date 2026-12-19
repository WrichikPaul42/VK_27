"""Task 2: Height-aware thermal solar panel inspection with SAHI switching and human-review triage.

GSD Basis Note:
- Expected Ground Sample Distance (GSD) is computed strictly from Skydroid C13 thermal specs:
  GSD = (pixel_pitch_m / focal_length_m) * altitude_m = (12e-6 / 9.1e-3) * altitude_m.
- The public training dataset (pkdarabi/solarpanel) contains NO altitude or GSD metadata, so
  its native GSD is UNKNOWN. The pixel threshold that triggers SAHI sliced inference is therefore
  a documented HEURISTIC anchored to the Task 1e validation scale-proxy curve.

Honest Claim Boundary:
- Validated on public thermal data with leak-free splits; Skydroid C13 and cross-site validation
  are pending.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

# Verify SAHI and the configured model_type ("ultralytics") at import time; fail loudly if unsupported.
try:
    import sahi
    from sahi.auto_model import AutoDetectionModel, MODEL_TYPE_TO_MODEL_CLASS_NAME
    from sahi.predict import get_sliced_prediction
except Exception as exc:
    raise ImportError(
        "Failed to import SAHI (`sahi.auto_model`, `sahi.predict`). "
        "Install/repair `sahi` before running inspect_panel.py."
    ) from exc

REQUIRED_SAHI_MODEL_TYPE = "ultralytics"
if REQUIRED_SAHI_MODEL_TYPE not in MODEL_TYPE_TO_MODEL_CLASS_NAME:
    raise RuntimeError(
        f"SAHI {getattr(sahi, '__version__', 'unknown')} does not support model_type='{REQUIRED_SAHI_MODEL_TYPE}'. "
        f"Registered types: {sorted(MODEL_TYPE_TO_MODEL_CLASS_NAME.keys())}"
    )

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SENSOR_YAML = ROOT / "configs" / "sensor_c13.yaml"
DEFAULT_REMEDIATION_YAML = ROOT / "configs" / "remediation.yaml"
DEFAULT_VAL_THRESH_JSON = ROOT / "reports" / "val_thresholds.json"
DEFAULT_DIAG_1E_JSON = ROOT / "reports" / "audit_val_diagnostics.json"

GSD_BASIS_STR = "C13 spec, dataset GSD unknown"
CLAIM_BOUNDARY = (
    "Validated on public thermal data with leak-free splits; "
    "Skydroid C13 and cross-site validation are pending."
)


def load_configs(
    sensor_yaml: Path = DEFAULT_SENSOR_YAML,
    remediation_yaml: Path = DEFAULT_REMEDIATION_YAML,
) -> Tuple[dict, dict]:
    s_path, r_path = Path(sensor_yaml), Path(remediation_yaml)
    if not s_path.exists():
        raise FileNotFoundError(f"Sensor config not found: {s_path}")
    if not r_path.exists():
        raise FileNotFoundError(f"Remediation config not found: {r_path}")
    sensor_cfg = yaml.safe_load(s_path.read_text())
    rem_cfg = yaml.safe_load(r_path.read_text())

    cfg_sahi_type = str(sensor_cfg.get("sahi_heuristic", {}).get("sahi_model_type", REQUIRED_SAHI_MODEL_TYPE))
    if cfg_sahi_type not in MODEL_TYPE_TO_MODEL_CLASS_NAME:
        raise RuntimeError(
            f"Configured sahi_model_type='{cfg_sahi_type}' in {s_path} is not supported by "
            f"SAHI {getattr(sahi, '__version__', 'unknown')}. "
            f"Available: {sorted(MODEL_TYPE_TO_MODEL_CLASS_NAME.keys())}"
        )
    return sensor_cfg, rem_cfg


def compute_gsd_and_sahi_decision(altitude_m: float, sensor_cfg: dict) -> dict:
    """Compute C13 GSD, expected target pixel sizes, and heuristic SAHI switching decision."""
    if altitude_m <= 0.0:
        raise ValueError(f"altitude_m must be positive, got {altitude_m}")

    th = sensor_cfg["thermal"]
    pv = sensor_cfg["pv_target_geometry"]
    sh = sensor_cfg["sahi_heuristic"]

    pitch_m = float(th["pixel_pitch_m"])
    focal_m = float(th["focal_length_m"])
    gsd_m_per_px = (pitch_m / focal_m) * float(altitude_m)

    cell_m = float(pv["single_cell_m"])
    mod_len_m = float(pv["module_length_m"])
    mod_wid_m = float(pv["module_width_m"])

    cell_px = cell_m / gsd_m_per_px
    mod_len_px = mod_len_m / gsd_m_per_px
    mod_wid_px = mod_wid_m / gsd_m_per_px

    min_cell_px = float(sh["min_cell_px_before_sahi"])
    use_sahi = cell_px < min_cell_px
    mode = "sahi_sliced" if use_sahi else "standard_full_frame"

    return {
        "altitude_m": round(float(altitude_m), 3),
        "gsd_m_per_px": round(gsd_m_per_px, 6),
        "gsd_cm_per_px": round(gsd_m_per_px * 100.0, 3),
        "gsd_basis": GSD_BASIS_STR,
        "expected_single_cell_px": round(cell_px, 2),
        "expected_module_length_px": round(mod_len_px, 2),
        "expected_module_width_px": round(mod_wid_px, 2),
        "sahi_min_cell_px_threshold": min_cell_px,
        "sahi_threshold_is_heuristic": bool(sh.get("is_heuristic", True)),
        "sahi_threshold_source": str(sh.get("threshold_source", "unspecified")),
        "use_sahi": use_sahi,
        "inference_mode": mode,
        "sahi_model_type": str(sh.get("sahi_model_type", REQUIRED_SAHI_MODEL_TYPE)),
        "slice_height": int(sh.get("slice_height", 320)),
        "slice_width": int(sh.get("slice_width", 320)),
        "overlap_height_ratio": float(sh.get("overlap_height_ratio", 0.25)),
        "overlap_width_ratio": float(sh.get("overlap_width_ratio", 0.25)),
        "decision_reason": (
            f"Heuristic SAHI trigger: expected single-cell size ({cell_px:.2f} px at {altitude_m:.1f} m AGL) "
            f"{'<' if use_sahi else '>='} threshold ({min_cell_px:.2f} px); "
            f"module footprint ~{mod_len_px:.1f}x{mod_wid_px:.1f} px. ({GSD_BASIS_STR}.)"
        ),
    }


def calibrate_sahi_threshold_from_1e(
    diag_1e_json: Path = DEFAULT_DIAG_1E_JSON,
    sensor_yaml: Path = DEFAULT_SENSOR_YAML,
) -> dict:
    """Update min_cell_px_before_sahi in sensor_c13.yaml from Task 1e val scale-proxy results."""
    d_path = Path(diag_1e_json)
    if not d_path.exists():
        raise FileNotFoundError(f"Task 1e diagnostics file not found: {d_path}. Run audit_val_diagnostics.py first.")
    diag = json.loads(d_path.read_text())
    rows = diag["task_1e_scale_proxy"]["results"]
    base_row = next(r for r in rows if abs(float(r["scale_factor"]) - 1.0) < 1e-6)
    base_map = float(base_row["mAP50_95"])

    # Find highest sub-1.0 scale where val mAP50-95 drops by >= 0.05 (5 points) relative to scale=1.0
    sub_rows = sorted([r for r in rows if float(r["scale_factor"]) < 1.0], key=lambda r: -float(r["scale_factor"]))
    chosen_row = None
    for r in sub_rows:
        if (base_map - float(r["mAP50_95"])) >= 0.05:
            chosen_row = r
            break

    if chosen_row is not None:
        # Use p10 min bbox side (clamped to [6.0, 20.0] px) as the heuristic floor for small faults
        raw_px = float(chosen_row["p10_gt_min_side_px"])
        new_thr = round(float(np.clip(raw_px, 6.0, 20.0)), 2)
        src_note = (
            f"heuristic_from_task_1e_val_scale_proxy: scale={chosen_row['scale_factor']} dropped val mAP50-95 "
            f"from {base_map:.4f} to {chosen_row['mAP50_95']:.4f} (p10_gt_min_side={raw_px:.2f}px)"
        )
    else:
        smallest = min(sub_rows, key=lambda r: float(r["scale_factor"]))
        raw_px = float(smallest["p10_gt_min_side_px"])
        new_thr = round(float(np.clip(raw_px, 6.0, 12.0)), 2)
        src_note = (
            f"heuristic_from_task_1e_val_scale_proxy: <0.05 drop down to scale={smallest['scale_factor']} "
            f"(mAP50-95={smallest['mAP50_95']:.4f}, p10_gt_min_side={raw_px:.2f}px)"
        )

    sensor_cfg = yaml.safe_load(Path(sensor_yaml).read_text())
    sensor_cfg["sahi_heuristic"]["min_cell_px_before_sahi"] = new_thr
    sensor_cfg["sahi_heuristic"]["threshold_source"] = src_note
    sensor_cfg["sahi_heuristic"]["is_heuristic"] = True
    Path(sensor_yaml).write_text(yaml.safe_dump(sensor_cfg, sort_keys=False))
    return {"min_cell_px_before_sahi": new_thr, "threshold_source": src_note}


def resolve_thresholds(
    conf_action_arg: Optional[float],
    conf_uncertain_arg: Optional[float],
    val_thresh_json: Path = DEFAULT_VAL_THRESH_JSON,
) -> Tuple[float, float, str]:
    if conf_action_arg is not None and conf_uncertain_arg is not None:
        ca, cu = float(conf_action_arg), float(conf_uncertain_arg)
        src = "cli_override"
    elif Path(val_thresh_json).exists():
        d = json.loads(Path(val_thresh_json).read_text())
        ca = float(d["conf_action"]) if conf_action_arg is None else float(conf_action_arg)
        cu = float(d["conf_uncertain"]) if conf_uncertain_arg is None else float(conf_uncertain_arg)
        src = str(val_thresh_json)
    else:
        ca = 0.25 if conf_action_arg is None else float(conf_action_arg)
        cu = 0.10 if conf_uncertain_arg is None else float(conf_uncertain_arg)
        src = "default_fallback_run_evaluate_val_to_freeze"
    if cu > ca:
        raise ValueError(f"conf_uncertain ({cu}) must be <= conf_action ({ca}).")
    return ca, cu, src


def normalize_sahi_device(device: str) -> str:
    d = str(device).strip().lower()
    if d == "cpu" or not torch.cuda.is_available():
        return "cpu"
    if d.startswith("cuda"):
        return d
    return f"cuda:{d}"


def run_thermal_detection(
    image_bgr: np.ndarray,
    weights_path: Path,
    imgsz: int,
    device: str,
    conf_uncertain: float,
    gsd_info: dict,
) -> List[dict]:
    """Run either standard full-frame YOLO inference or SAHI sliced inference."""
    weights_path = Path(weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    detections = []
    if gsd_info["use_sahi"]:
        sahi_dev = normalize_sahi_device(device)
        det_model = AutoDetectionModel.from_pretrained(
            model_type=gsd_info["sahi_model_type"],
            model_path=str(weights_path),
            confidence_threshold=float(conf_uncertain),
            device=sahi_dev,
            image_size=int(imgsz),
        )
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        sahi_res = get_sliced_prediction(
            image=img_rgb,
            detection_model=det_model,
            slice_height=int(gsd_info["slice_height"]),
            slice_width=int(gsd_info["slice_width"]),
            overlap_height_ratio=float(gsd_info["overlap_height_ratio"]),
            overlap_width_ratio=float(gsd_info["overlap_width_ratio"]),
            verbose=0,
        )
        for op in sahi_res.object_prediction_list:
            x1, y1, x2, y2 = [float(v) for v in op.bbox.to_xyxy()]
            detections.append({
                "class_name": str(op.category.name),
                "confidence": float(op.score.value),
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            })
    else:
        model = YOLO(str(weights_path))
        res = model.predict(
            image_bgr,
            imgsz=int(imgsz),
            conf=float(conf_uncertain),
            iou=0.60,
            max_det=150,
            device=device,
            verbose=False,
        )[0]
        names = res.names
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, cf, cid in zip(boxes.tolist(), confs.tolist(), clss.tolist()):
                detections.append({
                    "class_name": str(names[cid]),
                    "confidence": float(cf),
                    "bbox_xyxy": [round(float(v), 2) for v in box],
                })
    return detections


def run_rgb_soiling_classifier(rgb_image_path: Optional[Path], rgb_weights_path: Optional[Path], device: str) -> Optional[dict]:
    """Optional Track B RGB classifier hook (trained on close-up photos; unvalidated at 18 m drone GSD)."""
    if rgb_image_path is None or rgb_weights_path is None:
        return None
    rp, wp = Path(rgb_image_path), Path(rgb_weights_path)
    if not rp.exists():
        raise FileNotFoundError(f"RGB image not found: {rp}")
    if not wp.exists():
        raise FileNotFoundError(f"RGB checkpoint not found: {wp}")

    import timm
    from PIL import Image
    from torchvision import transforms

    ckpt = torch.load(str(wp), map_location="cpu")
    model_name = ckpt.get("model_name", "mobilenetv3_small_100")
    class_names = ckpt["class_names"]
    img_size = int(ckpt.get("img_size", 224))

    net = timm.create_model(model_name, pretrained=False, num_classes=len(class_names))
    net.load_state_dict(ckpt["state_dict"])
    dev = torch.device(normalize_sahi_device(device))
    net.to(dev).eval()

    tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    x = tfm(Image.open(rp).convert("RGB")).unsqueeze(0).to(dev)
    with torch.no_grad():
        probs = torch.softmax(net(x), dim=1)[0].cpu().numpy()
    top_idx = int(np.argmax(probs))
    return {
        "predicted_label": str(class_names[top_idx]),
        "confidence": round(float(probs[top_idx]), 4),
        "rgb_image": str(rp),
        "caveat": "Track B RGB classifier trained on close-up photos; unvalidated at 18 m drone GSD.",
    }


def apply_triage_rules(
    raw_detections: List[dict],
    rem_cfg: dict,
    conf_action: float,
    conf_uncertain: float,
    rgb_result: Optional[dict] = None,
) -> List[dict]:
    """Attach exact remediation.yaml triage rules, uncertainty bucket, and optional RGB soiling cross-check."""
    rem_classes = rem_cfg["classes"]
    unc_policy = rem_cfg["uncertain_detection_policy"]
    rgb_policy = rem_cfg["rgb_soiling_crosscheck_policy"]
    rgb_trigger_classes = set(rgb_policy["trigger_thermal_classes"])
    rgb_trigger_labels = {lbl.lower() for lbl in rgb_policy["trigger_rgb_labels"]}

    rgb_label = rgb_result["predicted_label"] if rgb_result else None
    rgb_is_soiling = (rgb_label is not None) and (rgb_label.lower() in rgb_trigger_labels)

    enriched = []
    for idx, det in enumerate(sorted(raw_detections, key=lambda d: -float(d["confidence"])), 1):
        cname = str(det["class_name"])
        conf = float(det["confidence"])
        if conf < conf_uncertain:
            continue
        if cname not in rem_classes:
            raise KeyError(
                f"Detector output class '{cname}' has no rule in remediation.yaml "
                f"(fail-loudly policy: no silent keyword fallback)."
            )

        rule = rem_classes[cname]
        if conf >= conf_action:
            bucket = "actionable_triage"
            priority = str(rule["priority"])
            status_label = "Detected (human review required)"
            action_text = str(rule["suggested_action"])
        else:
            bucket = "uncertain"
            priority = str(unc_policy["priority"])
            status_label = str(unc_policy["status_label"])
            action_text = str(unc_policy["suggested_action"])

        rgb_note = None
        if rgb_is_soiling and cname in rgb_trigger_classes:
            # Never auto-downgrade thermal priority; append cross-check note only.
            rgb_note = str(rgb_policy["cross_check_note"])

        enriched.append({
            "detection_id": f"DET_{idx:03d}",
            "class_name": cname,
            "confidence": round(conf, 4),
            "bbox_xyxy": det["bbox_xyxy"],
            "confidence_bucket": bucket,
            "status_label": status_label,
            "priority": priority,
            "suggested_action": action_text,
            "pattern_note": str(rule["pattern_note"]),
            "field_checks": list(rule["field_checks"]),
            "rgb_crosscheck_note": rgb_note,
        })
    return enriched


def render_annotated_image(image_bgr: np.ndarray, findings: List[dict], gsd_info: dict) -> np.ndarray:
    vis = image_bgr.copy()
    color_map = {
        "High": (0, 0, 230),
        "Medium": (0, 140, 255),
        "Low": (0, 200, 120),
        "Review": (220, 180, 0),
    }
    for f in findings:
        x1, y1, x2, y2 = [int(round(v)) for v in f["bbox_xyxy"]]
        col = color_map.get(f["priority"], (255, 255, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        tag = f"{f['class_name']} {f['confidence']:.2f} [{f['priority']}]"
        if f["confidence_bucket"] == "uncertain":
            tag += " ?"
        cv2.putText(vis, tag, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    banner = (
        f"AGL={gsd_info['altitude_m']}m | GSD={gsd_info['gsd_cm_per_px']}cm/px | "
        f"Mode={gsd_info['inference_mode']} | Cell~{gsd_info['expected_single_cell_px']}px"
    )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 22), (20, 20, 20), -1)
    cv2.putText(vis, banner, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
    return vis


def format_text_summary(report: dict) -> str:
    gsd = report["gsd_and_sahi"]
    lines = [
        "=== THERMAL SOLAR INSPECTION REPORT ===",
        f"Policy: {report['policy_banner']}",
        f"Claim Boundary: {report['claim_boundary']}",
        f"Image: {report['image_path']} ({report['image_width_px']}x{report['image_height_px']})",
        f"Altitude: {gsd['altitude_m']} m AGL | C13 GSD: {gsd['gsd_cm_per_px']} cm/px ({gsd['gsd_basis']})",
        f"Expected target sizes: single cell ~{gsd['expected_single_cell_px']} px | "
        f"module ~{gsd['expected_module_length_px']}x{gsd['expected_module_width_px']} px",
        f"Inference mode: {gsd['inference_mode']} | {gsd['decision_reason']}",
        f"Thresholds ({report['threshold_source']}): conf_action={report['conf_action']}, conf_uncertain={report['conf_uncertain']}",
    ]
    if report["rgb_crosscheck"] is not None:
        rc = report["rgb_crosscheck"]
        lines.append(f"RGB Cross-Check: label={rc['predicted_label']} (conf={rc['confidence']}) | {rc['caveat']}")
    lines.append(
        f"Findings: {report['summary_counts']['actionable']} actionable, "
        f"{report['summary_counts']['uncertain']} uncertain"
    )
    lines.append("-" * 68)
    if not report["findings"]:
        lines.append("No anomalies detected above conf_uncertain. (Not a guarantee of a fault-free array.)")
    for f in report["findings"]:
        lines.append(
            f"[{f['detection_id']}] {f['class_name']} | conf={f['confidence']:.3f} | "
            f"status={f['status_label']} | priority={f['priority']} | box={f['bbox_xyxy']}"
        )
        lines.append(f"  Action: {f['suggested_action']}")
        if f["rgb_crosscheck_note"]:
            lines.append(f"  RGB Cross-Check Note: {f['rgb_crosscheck_note']}")
    return "\n".join(lines) + "\n"


def inspect_single_image(
    image_path: Path,
    altitude_m: float,
    out_dir: Path,
    weights_path: Optional[Path] = None,
    imgsz: int = 640,
    device: str = "0",
    conf_action: Optional[float] = None,
    conf_uncertain: Optional[float] = None,
    sensor_yaml: Path = DEFAULT_SENSOR_YAML,
    remediation_yaml: Path = DEFAULT_REMEDIATION_YAML,
    rgb_image: Optional[Path] = None,
    rgb_weights: Optional[Path] = None,
    rgb_override_result: Optional[dict] = None,
    mock_detections: Optional[List[dict]] = None,
) -> dict:
    sensor_cfg, rem_cfg = load_configs(sensor_yaml, remediation_yaml)
    gsd_info = compute_gsd_and_sahi_decision(altitude_m, sensor_cfg)
    ca, cu, thr_src = resolve_thresholds(conf_action, conf_uncertain)

    img_p = Path(image_path)
    image_bgr = cv2.imread(str(img_p))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read thermal image: {img_p}")
    h, w = image_bgr.shape[:2]

    if mock_detections is not None:
        raw_dets = mock_detections
    else:
        if weights_path is None:
            raise ValueError("--weights is required unless mock_detections are supplied.")
        raw_dets = run_thermal_detection(image_bgr, weights_path, imgsz, device, cu, gsd_info)

    rgb_res = rgb_override_result if rgb_override_result is not None else run_rgb_soiling_classifier(rgb_image, rgb_weights, device)
    findings = apply_triage_rules(raw_dets, rem_cfg, ca, cu, rgb_result=rgb_res)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_img = render_annotated_image(image_bgr, findings, gsd_info)
    ann_path = out_dir / "annotated.jpg"
    cv2.imwrite(str(ann_path), ann_img)

    report = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "policy_banner": rem_cfg["policy_banner"],
        "claim_boundary": CLAIM_BOUNDARY,
        "gsd_basis": GSD_BASIS_STR,
        "image_path": str(img_p),
        "image_width_px": int(w),
        "image_height_px": int(h),
        "weights": str(weights_path) if weights_path else "mock_self_test",
        "conf_action": ca,
        "conf_uncertain": cu,
        "threshold_source": thr_src,
        "gsd_and_sahi": gsd_info,
        "rgb_crosscheck": rgb_res,
        "summary_counts": {
            "total": len(findings),
            "actionable": sum(1 for f in findings if f["confidence_bucket"] == "actionable_triage"),
            "uncertain": sum(1 for f in findings if f["confidence_bucket"] == "uncertain"),
        },
        "findings": findings,
        "artifacts": {
            "annotated_image": str(ann_path),
            "report_json": str(out_dir / "inspection_report.json"),
            "summary_txt": str(out_dir / "inspection_summary.txt"),
        },
    }

    (out_dir / "inspection_report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "inspection_summary.txt").write_text(format_text_summary(report))
    return report


def run_self_test():
    sensor_cfg, rem_cfg = load_configs()
    print(f"SAHI import verified: version={getattr(sahi, '__version__', 'unknown')} | model_type='{REQUIRED_SAHI_MODEL_TYPE}' OK")

    # 1. Verify GSD & SAHI switching across flight envelope (12m, 18m, 26m)
    for alt in (12.0, 18.0, 26.0):
        g = compute_gsd_and_sahi_decision(alt, sensor_cfg)
        print(
            f"  AGL={alt:4.1f}m -> GSD={g['gsd_cm_per_px']:.3f} cm/px | cell={g['expected_single_cell_px']:5.2f}px | "
            f"module={g['expected_module_length_px']:5.1f}x{g['expected_module_width_px']:4.1f}px | mode={g['inference_mode']}"
        )
    assert compute_gsd_and_sahi_decision(12.0, sensor_cfg)["use_sahi"] is False
    assert compute_gsd_and_sahi_decision(18.0, sensor_cfg)["use_sahi"] is True
    assert compute_gsd_and_sahi_decision(26.0, sensor_cfg)["use_sahi"] is True

    # 2. Verify fail-loudly on unknown class
    failed_loudly = False
    try:
        apply_triage_rules([{"class_name": "UnknownMagicFault", "confidence": 0.9, "bbox_xyxy": [0, 0, 10, 10]}], rem_cfg, 0.35, 0.15)
    except KeyError:
        failed_loudly = True
    assert failed_loudly, "Expected KeyError on unknown class!"

    # 3. End-to-end report + annotated image + RGB soiling cross-check test on a val image
    val_imgs = sorted((ROOT / "dataset_clean" / "val" / "images").glob("*"))
    mock_dets = [
        {"class_name": "SingleHotSpot", "confidence": 0.84, "bbox_xyxy": [120, 140, 175, 195]},
        {"class_name": "SingleDiode", "confidence": 0.18, "bbox_xyxy": [300, 220, 340, 260]},
    ]
    mock_rgb = {
        "predicted_label": "Dusty",
        "confidence": 0.78,
        "rgb_image": "mock_rgb_selftest.jpg",
        "caveat": "Track B RGB classifier trained on close-up photos; unvalidated at 18 m drone GSD.",
    }
    out_dir = ROOT / "reports" / "inspect_selftest"
    rep = inspect_single_image(
        image_path=val_imgs[0],
        altitude_m=18.0,
        out_dir=out_dir,
        conf_action=0.35,
        conf_uncertain=0.12,
        rgb_override_result=mock_rgb,
        mock_detections=mock_dets,
    )
    assert rep["gsd_basis"] == GSD_BASIS_STR
    assert rep["summary_counts"] == {"total": 2, "actionable": 1, "uncertain": 1}
    assert rep["findings"][0]["priority"] == "Medium"  # NOT downgraded by RGB soiling note
    assert "possible soiling: clean, then re-survey to confirm" in rep["findings"][0]["rgb_crosscheck_note"]
    assert rep["findings"][1]["status_label"] == "Uncertain, re-survey or review manually"
    print("\n--- Self-Test Text Summary Preview ---")
    print(Path(rep["artifacts"]["summary_txt"]).read_text())


def main():
    ap = argparse.ArgumentParser(description="Height-aware thermal solar panel inspection CLI.")
    ap.add_argument("--image", default=None, help="Path to input thermal image.")
    ap.add_argument("--altitude-m", type=float, default=18.0, help="Drone AGL altitude in metres.")
    ap.add_argument("--weights", default=None, help="Path to trained YOLO best.pt checkpoint.")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf-action", type=float, default=None)
    ap.add_argument("--conf-uncertain", type=float, default=None)
    ap.add_argument("--rgb-image", default=None, help="Optional co-located RGB image for Track B soiling cross-check.")
    ap.add_argument("--rgb-weights", default=None, help="Optional Track B MobileNetV3 checkpoint.")
    ap.add_argument("--out-dir", default=str(ROOT / "reports" / "inspect_out"))
    ap.add_argument("--calibrate-sahi-from-1e", action="store_true", help="Update sensor_c13.yaml SAHI threshold from Task 1e val results.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in SAHI import, GSD switching, and triage self-test.")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.calibrate_sahi_from_1e:
        res = calibrate_sahi_threshold_from_1e()
        print("Updated configs/sensor_c13.yaml SAHI heuristic from Task 1e:", json.dumps(res, indent=2))
        return
    if not args.image:
        raise ValueError("--image is required (or pass --self-test / --calibrate-sahi-from-1e).")

    rep = inspect_single_image(
        image_path=Path(args.image),
        altitude_m=args.altitude_m,
        out_dir=Path(args.out_dir),
        weights_path=Path(args.weights) if args.weights else None,
        imgsz=args.imgsz,
        device=args.device,
        conf_action=args.conf_action,
        conf_uncertain=args.conf_uncertain,
        rgb_image=Path(args.rgb_image) if args.rgb_image else None,
        rgb_weights=Path(args.rgb_weights) if args.rgb_weights else None,
    )
    print(Path(rep["artifacts"]["summary_txt"]).read_text())


if __name__ == "__main__":
    main()
