"""SolarScan ML — Thermal UAV Solar-Panel Inspection Workstation."""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# ==============================================================================
# 1. CONSTANTS & THEME
# ==============================================================================

APP_VERSION = "v1.0.1-public-validated"
MODEL_BADGE = "p4_palette_robust · yolo11s"
SCOPE_NOTICE = (
    "Validated on public thermal data only. Skydroid C13 field validation, "
    "lens calibration and cross-site generalisation are pending."
)
TRIAGE_BANNER = "Suggested triage for human review (operator policy)"
SIM_FLIGHT_LABEL = "Simulated pipeline integration test, not field validation"
JETSON_CAVEAT = "CPU latency is an estimated proxy for Jetson, not measured on a Jetson."
SENSITIVITY_CAVEAT = "Sensitivity ranking depends on assumed error magnitudes."

ROOT_DIR = Path(__file__).resolve().parent
THRESHOLDS_PATH = ROOT_DIR / "reports" / "val_thresholds.json"
REPORTS_DIR = ROOT_DIR / "reports"

ALLOWED_PRIORITIES = ("High", "Medium", "Low", "Review")
PRIORITY_RANK = {"High": 0, "Medium": 1, "Low": 2, "Review": 3, "None": 4}
PRIORITY_COLORS = {
    "High": "#ef4444",
    "Medium": "#f59e0b",
    "Low": "#14b8a6",
    "Review": "#3b82f6",
    "None": "#64748b",
}

DARK_SLATE_CSS = """
<style>
:root {
    --bg-primary: #0f172a;
    --bg-card: #1e293b;
    --border-slate: #334155;
    --text-main: #f1f5f9;
    --text-muted: #94a3b8;
}
.stApp {
    background-color: var(--bg-primary);
    color: var(--text-main);
}
.solar-header {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 16px;
}
.solar-header-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
}
.solar-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0;
    margin-right: 8px;
}
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid #475569;
    background-color: #0f172a;
    color: #e2e8f0;
}
.badge-model {
    border-color: #0ea5e9;
    color: #7dd3fc;
}
.scope-pill {
    display: inline-block;
    background-color: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.55);
    color: #fde68a;
    padding: 5px 12px;
    border-radius: 8px;
    font-size: 0.84rem;
    line-height: 1.35;
}
.kpi-card {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 14px 16px;
    height: 100%;
}
.kpi-label {
    font-size: 0.78rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
}
.kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #f8fafc;
}
.kpi-sub {
    font-size: 0.75rem;
    color: #cbd5e1;
    margin-top: 2px;
}
.prio-badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 6px;
    font-size: 0.76rem;
    font-weight: 700;
    color: #ffffff;
}
.wrapped-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
    margin-top: 8px;
    margin-bottom: 12px;
}
.wrapped-table th, .wrapped-table td {
    border: 1px solid #334155;
    padding: 8px 10px;
    text-align: left;
    vertical-align: top;
    white-space: normal;
    word-break: break-word;
}
.wrapped-table th {
    background-color: #1e293b;
    color: #e2e8f0;
}
.wrapped-table td {
    background-color: #0f172a;
    color: #f1f5f9;
}
.triage-action-box {
    background-color: #1e293b;
    border-left: 4px solid #38bdf8;
    padding: 10px 12px;
    border-radius: 6px;
    white-space: normal;
    word-break: break-word;
    line-height: 1.45;
    margin-top: 6px;
}
</style>
"""


# ==============================================================================
# 2. LOADERS, PARSERS & PURE HELPERS
# ==============================================================================


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict[str, float]:
    """Load frozen validation thresholds; fail loudly if missing or invalid."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required threshold file not found: {path}. "
            "Cannot run inspection without reports/val_thresholds.json."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if "conf_action" not in data or "conf_uncertain" not in data:
        raise ValueError(
            f"Threshold file {path} is missing 'conf_action' or 'conf_uncertain'."
        )
    return {
        "conf_action": float(data["conf_action"]),
        "conf_uncertain": float(data["conf_uncertain"]),
    }


@st.cache_data(show_spinner=False)
def load_json_cached(path_str: str) -> dict[str, Any] | None:
    """Lazily load a JSON artifact; return None if missing or unreadable."""
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def sanitize_filename(name: str) -> str:
    """Strip path traversal and unsafe characters while keeping a readable filename."""
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return cleaned or "upload.jpg"


def match_rgb_to_thermal(
    thermal_items: list[dict[str, Any]],
    rgb_items: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str], list[dict[str, str]]]:
    """Match uploaded RGB files to thermal files by filename stem (case-insensitive)."""
    rgb_by_stem: dict[str, dict[str, Any]] = {}
    for item in rgb_items:
        stem = Path(item["name"]).stem.lower()
        if stem not in rgb_by_stem:
            rgb_by_stem[stem] = item

    matched_for_thermal: dict[str, dict[str, Any]] = {}
    matched_rgb_stems: set[str] = set()
    match_rows: list[dict[str, str]] = []

    for t_item in thermal_items:
        t_name = t_item["name"]
        stem = Path(t_name).stem.lower()
        rgb_match = rgb_by_stem.get(stem)
        if rgb_match:
            matched_for_thermal[t_name] = rgb_match
            matched_rgb_stems.add(stem)
            match_rows.append(
                {
                    "Thermal Image": t_name,
                    "Paired RGB": rgb_match["name"],
                    "Match Status": "Matched by stem",
                }
            )
        else:
            match_rows.append(
                {
                    "Thermal Image": t_name,
                    "Paired RGB": "—",
                    "Match Status": "Thermal only",
                }
            )

    unmatched_rgb = [
        item["name"]
        for item in rgb_items
        if Path(item["name"]).stem.lower() not in matched_rgb_stems
    ]
    return matched_for_thermal, unmatched_rgb, match_rows


def build_cache_key(
    thermal_bytes: bytes,
    altitude_m: float,
    weights_path: str,
    device: str,
    rgb_bytes: bytes | None = None,
) -> str:
    """Build deterministic cache key using SHA-1 of bytes, weights mtime, altitude, and device."""
    h = hashlib.sha1()
    h.update(thermal_bytes)
    h.update(f"|alt={float(altitude_m):.3f}|dev={device}|w={weights_path}".encode("utf-8"))
    wp = Path(weights_path)
    mtime_ns = wp.stat().st_mtime_ns if wp.exists() else 0
    h.update(f"|mtime={mtime_ns}".encode("utf-8"))
    if rgb_bytes:
        h.update(b"|rgb=")
        h.update(hashlib.sha1(rgb_bytes).digest())
    return h.hexdigest()


def normalize_priority(raw_priority: Any) -> str:
    """Normalize priority to one of the four remediation.yaml values."""
    val = str(raw_priority or "Review").strip()
    return val if val in ALLOWED_PRIORITIES else "Review"


def parse_inspection_report(
    data: dict[str, Any] | None,
    conf_action: float,
    conf_uncertain: float,
) -> dict[str, Any]:
    """Defensively parse CLI inspection_report.json ('findings' or 'detections')."""
    if not isinstance(data, dict):
        data = {}

    raw_items = data.get("findings")
    if raw_items is None:
        raw_items = data.get("detections")
    if not isinstance(raw_items, list):
        raw_items = []

    parsed_findings: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items, 1):
        if not isinstance(item, dict):
            continue
        conf = float(item.get("confidence", 0.0))
        prio = normalize_priority(item.get("priority"))
        is_low_conf = conf_uncertain <= conf < conf_action
        bbox = item.get("bbox_xyxy") or item.get("bbox") or []
        bbox_str = (
            "[" + ", ".join(f"{float(v):.1f}" for v in bbox) + "]"
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4
            else "[]"
        )
        parsed_findings.append(
            {
                "det_id": str(item.get("detection_id") or item.get("id") or f"DET_{idx:03d}"),
                "class_name": str(item.get("class_name") or item.get("label") or "Unknown"),
                "confidence": conf,
                "priority": prio,
                "status": str(
                    item.get("status_label")
                    or item.get("status")
                    or ("Uncertain, re-survey or review manually" if is_low_conf else "Detected (human review required)")
                ),
                "bbox": bbox,
                "bbox_str": bbox_str,
                "suggested_action": str(
                    item.get("suggested_action")
                    or item.get("action")
                    or item.get("recommendation")
                    or TRIAGE_BANNER
                ),
                "pattern_note": str(item.get("pattern_note") or ""),
                "rgb_crosscheck_note": str(item.get("rgb_crosscheck_note") or ""),
                "low_confidence": is_low_conf,
                "actionable": conf >= conf_action,
            }
        )

    actionable_count = sum(1 for f in parsed_findings if f["actionable"])
    uncertain_count = sum(1 for f in parsed_findings if f["low_confidence"])
    high_count = sum(1 for f in parsed_findings if f["priority"] == "High")
    highest_priority = "None"
    if parsed_findings:
        highest_priority = min(
            (f["priority"] for f in parsed_findings),
            key=lambda p: PRIORITY_RANK.get(p, 99),
        )

    gsd_info = data.get("gsd_and_sahi") if isinstance(data.get("gsd_and_sahi"), dict) else {}
    inference_mode = str(
        gsd_info.get("inference_mode")
        or data.get("inference_mode")
        or "unknown"
    )
    rgb_crosscheck = data.get("rgb_crosscheck") if isinstance(data.get("rgb_crosscheck"), dict) else None

    return {
        "findings": parsed_findings,
        "actionable_count": actionable_count,
        "uncertain_count": uncertain_count,
        "high_count": high_count,
        "highest_priority": highest_priority,
        "inference_mode": inference_mode,
        "gsd_and_sahi": gsd_info,
        "rgb_crosscheck": rgb_crosscheck,
        "policy_banner": str(data.get("policy_banner") or TRIAGE_BANNER),
        "claim_boundary": str(data.get("claim_boundary") or SCOPE_NOTICE),
    }


def discover_local_samples(root: Path = ROOT_DIR) -> list[Path]:
    """Return demo_val.jpg and data/demo_samples/* while refusing any path containing 'test'."""
    candidates: list[Path] = []
    single = root / "data" / "demo_val.jpg"
    if single.is_file():
        candidates.append(single)
    samples_dir = root / "data" / "demo_samples"
    if samples_dir.is_dir():
        for p in sorted(samples_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                candidates.append(p)

    safe: list[Path] = []
    for p in candidates:
        if "test" in str(p).lower():
            raise ValueError(f"Refusing sample path containing 'test': {p}")
        safe.append(p)
    return safe


# ==============================================================================
# 3. CLI RUNNER
# ==============================================================================


def run_inspect_cli(
    thermal_name: str,
    thermal_bytes: bytes,
    altitude_m: float,
    weights_path: str,
    device: str,
    thresholds: dict[str, float],
    rgb_name: str | None = None,
    rgb_bytes: bytes | None = None,
    rgb_weights_path: str | None = None,
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """Run src.inspect_panel in a temp dir via subprocess list (no shell=True)."""
    t0 = time.perf_counter()
    safe_thermal = sanitize_filename(thermal_name)
    unique_prefix = hashlib.sha1(thermal_bytes).hexdigest()[:8]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        img_path = tmp_dir / f"{unique_prefix}_{safe_thermal}"
        img_path.write_bytes(thermal_bytes)
        out_dir = tmp_dir / "out"

        cmd = [
            sys.executable,
            "-m",
            "src.inspect_panel",
            "--image",
            str(img_path),
            "--altitude-m",
            str(altitude_m),
            "--weights",
            weights_path,
            "--out-dir",
            str(out_dir),
            "--device",
            device,
        ]

        if rgb_name and rgb_bytes:
            safe_rgb = sanitize_filename(rgb_name)
            rgb_path = tmp_dir / f"{unique_prefix}_rgb_{safe_rgb}"
            rgb_path.write_bytes(rgb_bytes)
            cmd.extend(["--rgb-image", str(rgb_path)])
            if rgb_weights_path and Path(rgb_weights_path).is_file():
                cmd.extend(["--rgb-weights", rgb_weights_path])

        env = os.environ.copy()
        env.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "Ultralytics"))

        proc = subprocess.run(
            cmd,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
        )
        elapsed = time.perf_counter() - t0

        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "Unknown CLI failure").strip()
            return {
                "ok": False,
                "error": err_msg,
                "filename": thermal_name,
                "rgb_filename": rgb_name,
                "altitude_m": altitude_m,
                "elapsed_sec": elapsed,
                "orig_bytes": thermal_bytes,
                "rgb_bytes": rgb_bytes,
                "ann_bytes": None,
                "report_json": {},
                "summary_txt": err_msg,
                "parsed": parse_inspection_report({}, thresholds["conf_action"], thresholds["conf_uncertain"]),
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            }

        ann_path = out_dir / "annotated.jpg"
        json_path = out_dir / "inspection_report.json"
        txt_path = out_dir / "inspection_summary.txt"

        report_json = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
        summary_txt = txt_path.read_text(encoding="utf-8") if txt_path.exists() else proc.stdout
        parsed = parse_inspection_report(
            report_json,
            conf_action=thresholds["conf_action"],
            conf_uncertain=thresholds["conf_uncertain"],
        )

        return {
            "ok": True,
            "error": None,
            "filename": thermal_name,
            "rgb_filename": rgb_name,
            "altitude_m": altitude_m,
            "elapsed_sec": elapsed,
            "orig_bytes": thermal_bytes,
            "rgb_bytes": rgb_bytes,
            "ann_bytes": ann_path.read_bytes() if ann_path.exists() else None,
            "report_json": report_json,
            "summary_txt": summary_txt,
            "parsed": parsed,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }


# ==============================================================================
# 4. EXPORTERS
# ==============================================================================


def build_findings_csv(results: list[dict[str, Any]]) -> str:
    """Build master CSV of all findings across the batch."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["image", "det_id", "class", "confidence", "priority", "status", "bbox", "action"]
    )
    for res in results:
        if not res.get("ok"):
            continue
        for f in res["parsed"]["findings"]:
            writer.writerow(
                [
                    res["filename"],
                    f["det_id"],
                    f["class_name"],
                    f"{f['confidence']:.4f}",
                    f["priority"],
                    f["status"],
                    f["bbox_str"],
                    f["suggested_action"],
                ]
            )
    return buf.getvalue()


def build_combined_json(results: list[dict[str, Any]], thresholds: dict[str, float]) -> str:
    """Build combined batch JSON report with claim boundaries."""
    payload = {
        "app_version": APP_VERSION,
        "model_badge": MODEL_BADGE,
        "policy_banner": TRIAGE_BANNER,
        "scope_notice": SCOPE_NOTICE,
        "thresholds": thresholds,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "images": [
            {
                "filename": r["filename"],
                "rgb_filename": r.get("rgb_filename"),
                "ok": r["ok"],
                "error": r.get("error"),
                "elapsed_sec": round(float(r.get("elapsed_sec", 0.0)), 3),
                "report": r.get("report_json", {}),
            }
            for r in results
        ],
    }
    return json.dumps(payload, indent=2)


def build_markdown_summary(results: list[dict[str, Any]], thresholds: dict[str, float]) -> str:
    """Build escaped Markdown summary for the batch."""
    total_act = sum(r["parsed"]["actionable_count"] for r in results if r["ok"])
    total_unc = sum(r["parsed"]["uncertain_count"] for r in results if r["ok"])
    total_high = sum(r["parsed"]["high_count"] for r in results if r["ok"])

    lines = [
        "# SolarScan ML — Batch Thermal Inspection Report",
        f"- **Version:** `{APP_VERSION}` | **Model:** `{MODEL_BADGE}`",
        f"- **Policy:** {TRIAGE_BANNER}",
        f"- **Thresholds:** `conf_action={thresholds['conf_action']}`, `conf_uncertain={thresholds['conf_uncertain']}`",
        f"- **Images:** {len(results)} | **Actionable:** {total_act} | **Uncertain/Review:** {total_unc} | **High Priority:** {total_high}",
        "",
    ]

    for r in results:
        safe_name = html.escape(r["filename"])
        lines.append(f"## {safe_name}")
        if not r["ok"]:
            lines.append(f"- **Status:** Error — `{html.escape(str(r.get('error', 'unknown')))}`")
            lines.append("")
            continue
        p = r["parsed"]
        lines.append(
            f"- **Altitude:** {r['altitude_m']:.1f} m AGL | **Inference Mode:** `{html.escape(p['inference_mode'])}` | "
            f"**Actionable:** {p['actionable_count']} | **Uncertain:** {p['uncertain_count']}"
        )
        if p["findings"]:
            lines.append("")
            lines.append("| ID | Class | Confidence | Priority | Status | Recommended Action |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for f in p["findings"]:
                lines.append(
                    f"| {html.escape(f['det_id'])} | {html.escape(f['class_name'])} | "
                    f"{f['confidence']:.3f} | {html.escape(f['priority'])} | "
                    f"{html.escape(f['status'])} | {html.escape(f['suggested_action'])} |"
                )
        else:
            lines.append("- No anomalies detected above `conf_uncertain`.")
        lines.append("")

    lines.extend(["---", f"**Scope Notice:** {SCOPE_NOTICE}"])
    return "\n".join(lines)


def build_html_report(results: list[dict[str, Any]], thresholds: dict[str, float]) -> str:
    """Build self-contained print-ready HTML with base64 annotated images and light-mode print CSS."""
    total_act = sum(r["parsed"]["actionable_count"] for r in results if r["ok"])
    total_unc = sum(r["parsed"]["uncertain_count"] for r in results if r["ok"])
    total_high = sum(r["parsed"]["high_count"] for r in results if r["ok"])
    gen_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    sections: list[str] = []
    for r in results:
        safe_name = html.escape(r["filename"])
        if not r["ok"]:
            sections.append(
                f"<section class='img-section'><h2>{safe_name}</h2>"
                f"<p class='err'>Inspection failed: {html.escape(str(r.get('error', 'unknown')))}</p></section>"
            )
            continue

        p = r["parsed"]
        img_tag = ""
        if r.get("ann_bytes"):
            b64 = base64.b64encode(r["ann_bytes"]).decode("ascii")
            img_tag = f"<img class='ann-img' src='data:image/jpeg;base64,{b64}' alt='Annotated {safe_name}'/>"

        if p["findings"]:
            rows_html = []
            for f in p["findings"]:
                color = PRIORITY_COLORS.get(f["priority"], "#64748b")
                rows_html.append(
                    "<tr>"
                    f"<td>{html.escape(f['det_id'])}</td>"
                    f"<td>{html.escape(f['class_name'])}</td>"
                    f"<td>{f['confidence']:.3f}</td>"
                    f"<td><span class='badge' style='background:{color};color:#fff;'>{html.escape(f['priority'])}</span></td>"
                    f"<td>{html.escape(f['status'])}</td>"
                    f"<td>{html.escape(f['bbox_str'])}</td>"
                    f"<td>{html.escape(f['suggested_action'])}</td>"
                    "</tr>"
                )
            table_html = (
                "<table><thead><tr>"
                "<th>ID</th><th>Class</th><th>Conf</th><th>Priority</th><th>Status</th><th>BBox</th><th>Recommended Action</th>"
                "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table>"
            )
        else:
            table_html = "<p>No anomalies detected above conf_uncertain.</p>"

        sections.append(
            f"<section class='img-section'>"
            f"<h2>{safe_name}</h2>"
            f"<p class='meta'>Altitude: {r['altitude_m']:.1f} m AGL | Mode: {html.escape(p['inference_mode'])} | "
            f"Actionable: {p['actionable_count']} | Uncertain: {p['uncertain_count']}</p>"
            f"{img_tag}{table_html}"
            f"</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>SolarScan ML — Inspection Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#0f172a; color:#f1f5f9; margin:24px; }}
  h1, h2 {{ color:#f8fafc; }}
  .pill {{ background:#334155; color:#fde68a; padding:8px 12px; border-radius:6px; font-size:0.9rem; margin-bottom:16px; }}
  .kpi-row {{ display:flex; gap:16px; flex-wrap:wrap; margin-bottom:20px; }}
  .kpi {{ background:#1e293b; border:1px solid #334155; border-radius:8px; padding:12px 16px; min-width:140px; }}
  .img-section {{ background:#1e293b; border:1px solid #334155; border-radius:8px; padding:16px; margin-bottom:20px; page-break-inside:avoid; }}
  .ann-img {{ max-width:560px; width:100%; border-radius:6px; margin:10px 0; border:1px solid #475569; }}
  .meta {{ color:#cbd5e1; font-size:0.9rem; }}
  table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:0.86rem; }}
  th, td {{ border:1px solid #334155; padding:8px; text-align:left; vertical-align:top; white-space:normal; word-break:break-word; }}
  th {{ background:#0f172a; }}
  .badge {{ padding:2px 8px; border-radius:4px; font-weight:600; font-size:0.78rem; }}
  footer {{ margin-top:24px; padding-top:12px; border-top:1px solid #334155; font-size:0.84rem; color:#94a3b8; }}
  @media print {{
    body {{ background:#ffffff; color:#0f172a; margin:12px; }}
    h1, h2 {{ color:#0f172a; }}
    .kpi, .img-section {{ background:#ffffff; border-color:#cbd5e1; color:#0f172a; }}
    th {{ background:#f1f5f9; color:#0f172a; }}
    td, th {{ border-color:#cbd5e1; color:#0f172a; }}
    .pill {{ background:#fef3c7; color:#92400e; border:1px solid #f59e0b; }}
    .meta, footer {{ color:#475569; }}
  }}
</style>
</head>
<body>
  <h1>SolarScan ML — Thermal Inspection Report</h1>
  <div class="pill">{html.escape(TRIAGE_BANNER)} &middot; Generated {html.escape(gen_ts)} &middot; {html.escape(APP_VERSION)}</div>
  <div class="kpi-row">
    <div class="kpi"><strong>Images</strong><br/>{len(results)}</div>
    <div class="kpi"><strong>Actionable (&ge; {thresholds['conf_action']})</strong><br/>{total_act}</div>
    <div class="kpi"><strong>Uncertain / Review</strong><br/>{total_unc}</div>
    <div class="kpi"><strong>High Priority</strong><br/>{total_high}</div>
  </div>
  {''.join(sections)}
  <footer>
    <strong>Claim Boundary:</strong> {html.escape(SCOPE_NOTICE)}
  </footer>
</body>
</html>
"""


def build_zip_bundle(results: list[dict[str, Any]], thresholds: dict[str, float]) -> bytes:
    """Build an in-memory ZIP bundle with annotated images, HTML, CSV, and JSON."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("inspection_report.html", build_html_report(results, thresholds))
        zf.writestr("findings_master.csv", build_findings_csv(results))
        zf.writestr("batch_report.json", build_combined_json(results, thresholds))
        zf.writestr("summary.md", build_markdown_summary(results, thresholds))
        for res in results:
            if res.get("ok") and res.get("ann_bytes"):
                stem = Path(sanitize_filename(res["filename"])).stem
                zf.writestr(f"annotated/{stem}_annotated.jpg", res["ann_bytes"])
    buf.seek(0)
    return buf.getvalue()


# ==============================================================================
# 5. UI RENDERERS
# ==============================================================================


def render_priority_badge(priority: str) -> str:
    color = PRIORITY_COLORS.get(priority, "#64748b")
    return f"<span class='prio-badge' style='background-color:{color};'>{html.escape(priority)}</span>"


def render_wrapped_findings_table(findings: list[dict[str, Any]]) -> None:
    """Render findings as an HTML table so Recommended Action wraps completely."""
    rows_html = []
    for f in findings:
        low_flag = " (Low conf)" if f["low_confidence"] else ""
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(f['det_id'])}</td>"
            f"<td>{html.escape(f['class_name'])}</td>"
            f"<td>{f['confidence']:.3f}{low_flag}</td>"
            f"<td>{render_priority_badge(f['priority'])}</td>"
            f"<td>{html.escape(f['status'])}</td>"
            f"<td>{html.escape(f['bbox_str'])}</td>"
            f"<td>{html.escape(f['suggested_action'])}</td>"
            "</tr>"
        )
    table_html = (
        "<table class='wrapped-table'><thead><tr>"
        "<th>DET ID</th><th>Class</th><th>Conf</th><th>Priority</th><th>Status</th><th>BBox</th><th>Recommended Action</th>"
        "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_tab_overview(results: list[dict[str, Any]], thresholds: dict[str, float]) -> None:
    ok_results = [r for r in results if r["ok"]]
    total_act = sum(r["parsed"]["actionable_count"] for r in ok_results)
    total_unc = sum(r["parsed"]["uncertain_count"] for r in ok_results)
    total_high = sum(r["parsed"]["high_count"] for r in ok_results)
    avg_sec = (
        sum(float(r.get("elapsed_sec", 0.0)) for r in ok_results) / len(ok_results)
        if ok_results
        else 0.0
    )

    cols = st.columns(5)
    kpis = [
        ("Images Inspected", str(len(results)), f"{len(ok_results)} succeeded"),
        ("Actionable Faults", str(total_act), f"conf >= {thresholds['conf_action']}"),
        ("Uncertain / Review", str(total_unc), f"{thresholds['conf_uncertain']}–{thresholds['conf_action']}"),
        ("High-Priority", str(total_high), "Immediate review"),
        ("Avg Time / Image", f"{avg_sec:.2f} s", "CLI wall-clock"),
    ]
    for col, (lbl, val, sub) in zip(cols, kpis):
        col.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>{html.escape(lbl)}</div>"
            f"<div class='kpi-value'>{html.escape(val)}</div>"
            f"<div class='kpi-sub'>{html.escape(sub)}</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br/>", unsafe_allow_html=True)
    all_findings = [f for r in ok_results for f in r["parsed"]["findings"]]
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Fault-Class Distribution")
        if all_findings:
            cls_counts = pd.Series([f["class_name"] for f in all_findings]).value_counts()
            st.bar_chart(cls_counts)
        else:
            st.info("No detections above conf_uncertain in this batch.")
    with c_right:
        st.subheader("Priority Breakdown")
        if all_findings:
            prio_counts = (
                pd.Series([f["priority"] for f in all_findings])
                .value_counts()
                .reindex(list(ALLOWED_PRIORITIES), fill_value=0)
            )
            st.bar_chart(prio_counts)
        else:
            st.info("No priority items to chart.")

    st.subheader("Batch Image Summary (Sorted by Highest Severity)")
    sorted_results = sorted(
        results,
        key=lambda r: (
            PRIORITY_RANK.get(r["parsed"]["highest_priority"], 99),
            -r["parsed"]["actionable_count"],
            r["filename"],
        ),
    )
    summary_rows = []
    for r in sorted_results:
        p = r["parsed"]
        summary_rows.append(
            {
                "Filename": r["filename"],
                "Actionable": p["actionable_count"],
                "Uncertain": p["uncertain_count"],
                "Highest Priority": p["highest_priority"] if r["ok"] else "Error",
                "Inference Mode": p["inference_mode"] if r["ok"] else "—",
                "Status": "OK" if r["ok"] else f"Failed: {str(r.get('error', ''))[:80]}",
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)


def render_tab_inspector(results: list[dict[str, Any]], thresholds: dict[str, float]) -> None:
    sorted_results = sorted(
        results,
        key=lambda r: (
            PRIORITY_RANK.get(r["parsed"]["highest_priority"], 99),
            -r["parsed"]["actionable_count"],
            r["filename"],
        ),
    )
    names = [r["filename"] for r in sorted_results]
    if not names:
        st.info("No inspected images available.")
        return

    if "inspector_idx" not in st.session_state or st.session_state["inspector_idx"] >= len(names):
        st.session_state["inspector_idx"] = 0

    nav1, nav2, nav3, nav4 = st.columns([1, 4, 1, 2])
    with nav1:
        if st.button("Previous", use_container_width=True):
            st.session_state["inspector_idx"] = (st.session_state["inspector_idx"] - 1) % len(names)
    with nav3:
        if st.button("Next", use_container_width=True):
            st.session_state["inspector_idx"] = (st.session_state["inspector_idx"] + 1) % len(names)
    with nav2:
        chosen = st.selectbox(
            "Select Image (default: highest severity)",
            names,
            index=st.session_state["inspector_idx"],
            label_visibility="collapsed",
        )
        st.session_state["inspector_idx"] = names.index(chosen)
    with nav4:
        full_width = st.toggle("Full-width image view", value=False)

    res = sorted_results[st.session_state["inspector_idx"]]
    if not res["ok"]:
        st.error(f"Inspection failed for {res['filename']}")
        st.code(res.get("error") or "Unknown error")
        return

    p = res["parsed"]
    st.caption(
        f"**{TRIAGE_BANNER}** · Mode: `{p['inference_mode']}` · Altitude: `{res['altitude_m']:.1f} m AGL` · "
        f"Thresholds: `conf_action={thresholds['conf_action']}`, `conf_uncertain={thresholds['conf_uncertain']}`"
    )

    if full_width:
        st.image(res["orig_bytes"], caption="Original Thermal", use_container_width=True)
        if res["ann_bytes"]:
            st.image(res["ann_bytes"], caption="Annotated Detections", use_container_width=True)
        if res["rgb_bytes"]:
            st.image(res["rgb_bytes"], caption="Paired RGB (Advisory Visual Context Only)", use_container_width=True)
    else:
        cols = st.columns(3 if res["rgb_bytes"] else 2)
        cols[0].image(res["orig_bytes"], caption="Original Thermal", use_container_width=True)
        if res["ann_bytes"]:
            cols[1].image(res["ann_bytes"], caption="Annotated Detections", use_container_width=True)
        if res["rgb_bytes"]:
            cols[2].image(res["rgb_bytes"], caption="Paired RGB (Advisory Visual Context Only)", use_container_width=True)

    if p["rgb_crosscheck"]:
        rc = p["rgb_crosscheck"]
        st.info(
            f"Advisory RGB Cross-Check: **{rc.get('predicted_label', 'Unknown')}** "
            f"(conf={rc.get('confidence', 0):.2f}) — {rc.get('caveat', 'Advisory only; never downgrades thermal findings.')}"
        )

    findings = p["findings"]
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        prio_filter = st.multiselect(
            "Filter by Priority",
            list(ALLOWED_PRIORITIES),
            default=list(ALLOWED_PRIORITIES),
        )
    with f_col2:
        classes = sorted({f["class_name"] for f in findings})
        class_filter = st.multiselect("Filter by Fault Class", classes, default=classes)

    filtered = [
        f for f in findings
        if f["priority"] in prio_filter and f["class_name"] in class_filter
    ]

    st.subheader(f"Findings ({len(filtered)} shown)")
    if not filtered:
        st.info("No findings match the current filters.")
        return

    render_wrapped_findings_table(filtered)

    st.subheader("Triage Cards")
    for f in filtered:
        low_tag = " · [LOW-CONFIDENCE REVIEW]" if f["low_confidence"] else ""
        header = f"{f['det_id']} — {f['class_name']} | conf={f['confidence']:.3f} | {f['priority']}{low_tag}"
        with st.expander(header, expanded=(f["priority"] == "High")):
            st.markdown(
                f"{render_priority_badge(f['priority'])} &nbsp; "
                f"**Status:** {html.escape(f['status'])} &nbsp; | &nbsp; "
                f"**BBox:** `{f['bbox_str']}`",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div class='triage-action-box'>{html.escape(f['suggested_action'])}</div>",
                unsafe_allow_html=True,
            )
            if f["pattern_note"]:
                st.caption(f"Pattern note: {f['pattern_note']}")
            if f["rgb_crosscheck_note"]:
                st.caption(f"RGB advisory note: {f['rgb_crosscheck_note']}")


def render_tab_reports(results: list[dict[str, Any]], thresholds: dict[str, float]) -> None:
    st.subheader("Export Center")
    st.caption(f"All exports include the scope notice: {SCOPE_NOTICE}")

    html_str = build_html_report(results, thresholds)
    csv_str = build_findings_csv(results)
    json_str = build_combined_json(results, thresholds)
    md_str = build_markdown_summary(results, thresholds)
    zip_bytes = build_zip_bundle(results, thresholds)

    d1, d2, d3, d4, d5 = st.columns(5)
    d1.download_button("HTML (Print-Ready)", html_str, "solarscan_report.html", "text/html", use_container_width=True)
    d2.download_button("Master CSV", csv_str, "solarscan_findings.csv", "text/csv", use_container_width=True)
    d3.download_button("Combined JSON", json_str, "solarscan_batch.json", "application/json", use_container_width=True)
    d4.download_button("Markdown", md_str, "solarscan_summary.md", "text/markdown", use_container_width=True)
    d5.download_button("ZIP Bundle", zip_bytes, "solarscan_bundle.zip", "application/zip", use_container_width=True)

    st.divider()
    options = ["Batch Summary (Markdown)"] + [f"Per-Image: {r['filename']}" for r in results]
    selected = st.selectbox("Preview Report", options)
    if selected == "Batch Summary (Markdown)":
        st.markdown(md_str)
    else:
        idx = options.index(selected) - 1
        r = results[idx]
        st.code(r["summary_txt"], language="text")
        with st.expander("Raw JSON"):
            st.json(r.get("report_json", {}))


def render_tab_validation() -> None:
    st.subheader("Public Benchmark Validation (imgsz 640, public test set)")
    eval_test = load_json_cached(str(REPORTS_DIR / "eval_test.json"))
    eval_op = load_json_cached(str(REPORTS_DIR / "eval_test_operational.json"))
    edge_rep = load_json_cached(str(REPORTS_DIR / "edge_export_report.json"))
    sens_rep = load_json_cached(str(REPORTS_DIR / "sim_sensitivity" / "sensitivity_report.json"))
    sim_b = load_json_cached(str(REPORTS_DIR / "sim_flight_option_b" / "sim_flight_report.json"))

    def fmt_ci(metric_dict: Any) -> str:
        if not isinstance(metric_dict, dict) or "point" not in metric_dict:
            return "not available"
        ci = metric_dict.get("ci95")
        if isinstance(ci, list) and len(ci) == 2:
            return f"{metric_dict['point']:.4f} (95% CI [{ci[0]:.4f}, {ci[1]:.4f}])"
        return f"{metric_dict['point']:.4f}"

    overall = (eval_test or {}).get("overall", {})
    n_test = (eval_test or {}).get("n_images", "not available")
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Test mAP50 (imgsz 640, public test set)</div>"
        f"<div class='kpi-value'>{fmt_ci(overall.get('mAP50'))}</div>"
        f"<div class='kpi-sub'>n = {n_test}</div></div>",
        unsafe_allow_html=True,
    )
    c2.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Test mAP50-95 (imgsz 640, public test set)</div>"
        f"<div class='kpi-value'>{fmt_ci(overall.get('mAP50_95'))}</div>"
        f"<div class='kpi-sub'>n = {n_test}</div></div>",
        unsafe_allow_html=True,
    )

    if isinstance(eval_op, dict) and isinstance(eval_op.get("class_agnostic_box_IoU50"), dict):
        ca = eval_op["class_agnostic_box_IoU50"]
        op_val = f"F1 {ca.get('f1', 'not available')} (P={ca.get('precision', 'n/a')}, R={ca.get('recall', 'n/a')})"
        fr = eval_op.get("fault_containing_frame_recall", {})
        op_sub = f"Frame recall: {fr.get('recalled', '?')}/{fr.get('total', '?')} ({fr.get('recall', 'not available')})"
    else:
        op_val = "not available"
        op_sub = "eval_test_operational.json missing"
    c3.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Operational IoU@0.50 (imgsz 640, public test set)</div>"
        f"<div class='kpi-value' style='font-size:1.15rem;'>{op_val}</div>"
        f"<div class='kpi-sub'>{op_sub}</div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("<br/>", unsafe_allow_html=True)
    st.subheader("Edge ONNX Export & Latency Proxy")
    if isinstance(edge_rep, dict):
        parity = edge_rep.get("parity_check", {})
        lat = edge_rep.get("cpu_latency_proxy_ms_per_frame", {})
        st.write(
            f"- **ONNX Size:** {edge_rep.get('onnx_size_mb', 'not available')} MB | "
            f"**Parity Pass:** {parity.get('parity_pass', 'not available')} "
            f"({parity.get('matched_ge_090_iou', 'n/a')}/{parity.get('pt_detections', 'n/a')} matched, "
            f"mean IoU={parity.get('mean_matched_iou', 'n/a')}, max |Δconf|={parity.get('max_abs_conf_diff', 'n/a')})"
        )
        st.write(
            f"- **CPU Latency (640):** ONNX `{lat.get('onnx_640_cpu_ms', 'not available')} ms` vs. "
            f"PyTorch `{lat.get('pytorch_640_cpu_ms', 'not available')} ms` — **{JETSON_CAVEAT}**"
        )
    else:
        st.info("Edge export report: not available.")

    st.divider()
    st.subheader(f"Localization Sensitivity & Flight Context ({SIM_FLIGHT_LABEL})")
    st.caption(f"{SIM_FLIGHT_LABEL}. {SENSITIVITY_CAVEAT}")

    if isinstance(sens_rep, dict) and isinstance(sens_rep.get("rows"), list):
        rows = sorted(
            sens_rep["rows"],
            key=lambda x: float(x.get("median_position_error_m", 0.0)),
            reverse=True,
        )
        sens_df = pd.DataFrame(
            [
                {
                    "Scenario": r.get("scenario", "not available"),
                    "Median Error (m)": r.get("median_position_error_m", "not available"),
                    "p90 Error (m)": r.get("p90_position_error_m", "not available"),
                    "Duplicate Clusters": r.get("duplicate_confirmed_clusters", "not available"),
                    "Confirmed FAs": r.get("confirmed_false_alarms", "not available"),
                    "Recall": r.get("recall", "not available"),
                }
                for r in rows
            ]
        )
        st.dataframe(sens_df, use_container_width=True, hide_index=True)
    else:
        st.info("Sensitivity report: not available.")

    map_path = REPORTS_DIR / "sim_flight_option_b" / "sim_flight_map.png"
    if map_path.exists():
        st.image(str(map_path), caption=f"{SIM_FLIGHT_LABEL} — {SENSITIVITY_CAVEAT}", use_container_width=True)
    else:
        st.info("Simulated flight map image: not available.")

    if isinstance(sim_b, dict):
        un = sim_b.get("unanchored_results", {})
        an = sim_b.get("anchored_results", {})
        st.caption(
            f"Option B self-consistency ({SIM_FLIGHT_LABEL}): unanchored median "
            f"{un.get('median_position_error_m', 'not available')} m -> GCP-anchored median "
            f"{an.get('median_position_error_m', 'not available')} m."
        )


# ==============================================================================
# 6. MAIN APPLICATION
# ==============================================================================


def main() -> None:
    st.set_page_config(page_title="SolarScan ML — Thermal Inspection", layout="wide")
    st.markdown(DARK_SLATE_CSS, unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="solar-header">
            <div class="solar-header-top">
                <span class="solar-title">SolarScan ML — Thermal UAV Inspection</span>
                <span class="badge">{html.escape(APP_VERSION)}</span>
                <span class="badge badge-model">{html.escape(MODEL_BADGE)}</span>
            </div>
            <div class="scope-pill">{html.escape(SCOPE_NOTICE)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        thresholds = load_thresholds()
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.stop()

    if "batch_cache" not in st.session_state:
        st.session_state["batch_cache"] = {}
    if "active_batch_keys" not in st.session_state:
        st.session_state["active_batch_keys"] = []

    with st.sidebar:
        st.header("Inspection Controls")
        thermal_uploads = st.file_uploader(
            "Thermal Images (required)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        rgb_uploads = st.file_uploader(
            "Paired RGB Images (optional, matched by stem)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        altitude_m = st.slider("Flight Altitude (AGL, m)", 8.0, 35.0, 18.0, 0.5)
        weights_path = st.text_input("Model Weights (.pt)", "../solar_inspect_weights/best.pt")
        rgb_weights_path = st.text_input("Optional RGB Weights (.pt)", "")
        device = st.selectbox("Device", ["cpu", "mps", "0"], index=0)

        c_run, c_demo = st.columns(2)
        run_btn = c_run.button("Run Batch", type="primary", use_container_width=True)
        demo_btn = c_demo.button("Load Local Sample", use_container_width=True)

        st.caption(
            f"Thresholds from `val_thresholds.json`: "
            f"`conf_action={thresholds['conf_action']}`, `conf_uncertain={thresholds['conf_uncertain']}`"
        )

    thermal_items = [{"name": f.name, "bytes": f.getvalue()} for f in (thermal_uploads or [])]
    rgb_items = [{"name": f.name, "bytes": f.getvalue()} for f in (rgb_uploads or [])]

    if demo_btn:
        try:
            sample_paths = discover_local_samples()
        except ValueError as exc:
            st.error(str(exc))
            sample_paths = []
        if not sample_paths:
            st.warning("No local sample found in `data/demo_val.jpg` or `data/demo_samples/`.")
        else:
            thermal_items = [{"name": p.name, "bytes": p.read_bytes()} for p in sample_paths]
            rgb_items = []
            run_btn = True

    matched_rgb, unmatched_rgb, match_rows = match_rgb_to_thermal(thermal_items, rgb_items)

    if thermal_items and (rgb_items or len(thermal_items) > 1):
        with st.expander("Upload & RGB Stem-Match Table", expanded=bool(unmatched_rgb)):
            st.dataframe(pd.DataFrame(match_rows), use_container_width=True, hide_index=True)
            if unmatched_rgb:
                st.warning("Unmatched RGB files (ignored without failing): " + ", ".join(unmatched_rgb))

    if run_btn:
        if not thermal_items:
            st.warning("Upload at least one thermal image or click **Load Local Sample**.")
        elif not Path(weights_path).is_file():
            st.error(f"Weights file not found: `{weights_path}`. Provide a valid `.pt` path before running.")
        else:
            prog = st.progress(0.0)
            status_box = st.empty()
            batch_keys: list[str] = []
            total = len(thermal_items)

            for idx, item in enumerate(thermal_items, 1):
                t_name = item["name"]
                t_bytes = item["bytes"]
                rgb_pair = matched_rgb.get(t_name)
                r_name = rgb_pair["name"] if rgb_pair else None
                r_bytes = rgb_pair["bytes"] if rgb_pair else None

                key = build_cache_key(t_bytes, altitude_m, weights_path, device, r_bytes)
                batch_keys.append(key)
                status_box.info(f"Inspecting image {idx}/{total}: {t_name}")

                if key not in st.session_state["batch_cache"]:
                    try:
                        res = run_inspect_cli(
                            thermal_name=t_name,
                            thermal_bytes=t_bytes,
                            altitude_m=altitude_m,
                            weights_path=weights_path,
                            device=device,
                            thresholds=thresholds,
                            rgb_name=r_name,
                            rgb_bytes=r_bytes,
                            rgb_weights_path=rgb_weights_path.strip() or None,
                        )
                    except Exception as exc:
                        res = {
                            "ok": False,
                            "error": str(exc),
                            "filename": t_name,
                            "rgb_filename": r_name,
                            "altitude_m": altitude_m,
                            "elapsed_sec": 0.0,
                            "orig_bytes": t_bytes,
                            "rgb_bytes": r_bytes,
                            "ann_bytes": None,
                            "report_json": {},
                            "summary_txt": str(exc),
                            "parsed": parse_inspection_report({}, thresholds["conf_action"], thresholds["conf_uncertain"]),
                            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                        }
                    st.session_state["batch_cache"][key] = res

                prog.progress(idx / total)

            st.session_state["active_batch_keys"] = batch_keys
            status_box.success(f"Completed batch inspection ({total} image(s)).")

    active_results = [
        st.session_state["batch_cache"][k]
        for k in st.session_state["active_batch_keys"]
        if k in st.session_state["batch_cache"]
    ]

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Batch Overview",
            "Image Inspector",
            "Reports & Export Center",
            "Validation & Simulated Flight Context",
        ]
    )

    with tab1:
        if active_results:
            render_tab_overview(active_results, thresholds)
        else:
            st.info("Upload thermal images and click **Run Batch** (or **Load Local Sample**) to populate the batch overview.")

    with tab2:
        if active_results:
            render_tab_inspector(active_results, thresholds)
        else:
            st.info("No inspected images yet. Run a batch from the sidebar.")

    with tab3:
        if active_results:
            render_tab_reports(active_results, thresholds)
        else:
            st.info("Run a batch first to preview and download HTML, CSV, JSON, Markdown, and ZIP reports.")

    with tab4:
        render_tab_validation()


if __name__ == "__main__":
    main()
