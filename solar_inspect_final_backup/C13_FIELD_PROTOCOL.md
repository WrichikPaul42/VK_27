# Skydroid C13 Field Validation & Domain Adaptation Protocol

**Purpose:** Transition the pipeline from public thermal benchmark validation (`pkdarabi/solarpanel`) to verified field operation on Skydroid C13 hardware.

## 1. Pre-Flight Lab Calibration
- Measure true thermal camera intrinsics (`fx, fy, cx, cy`) and radial distortion (`k1, k2`) using a heated checkerboard/fiducial target to replace spec-only defaults in `configs/sensor_c13.yaml`.
- Measure video-to-MAVLink telemetry timestamp offset (`ms`) via a physical LED/thermal shutter sync pulse.

## 2. Field Data Collection (2 Separate Flights)
- **Flight A (Adaptation & Calibration):** Fly at `18 m` AGL (and one `12 m` / `26 m` pass) at `3.5 m/s`, nadir (`-90 deg`), White-Hot 8-bit grayscale, logging synchronized `10 Hz` GNSS + gimbal IMU telemetry and at least 2 surveyed Ground Control Points (GCPs).
- **Flight B (Held-Out Field Test):** Fly a separate array block or separate day/irradiance window. **Hold out Flight B completely**—zero frames from Flight B may enter training or threshold tuning.

## 3. Labeling & Fine-Tuning
- Label `100–200` representative frames from Flight A using the exact 8 fault classes in `configs/remediation.yaml` (plus explicit fault-free frames for real negative false-alarm measurement).
- Fine-tune only the detection head / last layers of `p4_palette_robust` on Flight A (preserving `p4` augmentations), validating on a geographically disjoint subset of Flight A.
- Re-calibrate `conf_action`, `conf_uncertain`, and the `imgsz=640 vs 960 vs SAHI` rule strictly on Flight A's validation subset.

## 4. Field Acceptance Evaluation (Flight B — One-Time)
- Evaluate one time on Flight B: per-class AP, class-agnostic fault P/R/F1, real negative-frame false alarms per 100 panels, and GCP-anchored vs. unanchored localization error against ground-truthed panel IDs.
