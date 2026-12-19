#!/usr/bin/env python3
"""Release verification for solar_inspect. Read-only: never runs the detector on test."""
import argparse, hashlib, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# From the earlier verification report; confirm against reports/protocol_addendum_commit.json
EXPECTED_FROZEN_TEST_CSV_SHA256 = "21fe19fd79f37951e1ab08eac78552f545deff6323bf41e3977badadbf8885ad"

REQUIRED = [
    "PROTOCOL_ADDENDUM.md", "LIMITATIONS.md", "C13_FIELD_PROTOCOL.md",
    "configs/sensor_c13.yaml", "configs/remediation.yaml",
    "splits/frozen_test.csv", "splits/frozen_test_images.sha256",
    "reports/TEST_EVAL_DONE.lock", "reports/eval_test.json",
    "reports/eval_test_operational.json", "reports/eval_val.json",
    "reports/val_thresholds.json", "reports/phase2_val_diagnostics.json",
    "reports/edge_export_report.json", "reports/sim_sensitivity/sensitivity_report.json",
    "reports/sim_flight_option_b/sim_flight_report.json", "reports/train_runs.jsonl",
    "tests/test_pipeline.py",
]
EXPECTED = ["README.md"]  # warn only until the README is approved and committed


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verify_manifest(manifest):
    ok = bad = missing = 0
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, name = line.partition(" ")
        name = name.lstrip(" *")
        p = Path(name) if Path(name).is_absolute() else ROOT / name
        if not p.exists() and "dataset_clean" in Path(name).parts:
            parts = Path(name).parts
            p = ROOT.joinpath(*parts[parts.index("dataset_clean"):])
        if not p.exists():
            missing += 1
        elif sha256_file(p) == digest:
            ok += 1
        else:
            bad += 1
    return ok, bad, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", help="folder holding best.pt / best.onnx (kept outside git)")
    args = ap.parse_args()
    results = []  # (status, name, detail)

    for rel in REQUIRED:
        results.append(("PASS" if (ROOT / rel).exists() else "FAIL", f"required: {rel}", ""))
    for rel in EXPECTED:
        results.append(("PASS" if (ROOT / rel).exists() else "WARN", f"expected: {rel}", ""))

    csv = ROOT / "splits/frozen_test.csv"
    if csv.exists():
        got = sha256_file(csv)
        results.append(("PASS" if got == EXPECTED_FROZEN_TEST_CSV_SHA256 else "FAIL",
                        "frozen_test.csv sha256", got[:16] + "..."))

    man = ROOT / "splits/frozen_test_images.sha256"
    if man.exists():
        ok, bad, miss = verify_manifest(man)
        status = "PASS" if bad == 0 and miss == 0 and ok > 0 else "FAIL"
        results.append((status, "test image manifest", f"ok={ok} mismatched={bad} missing={miss}"))

    lock = ROOT / "reports/TEST_EVAL_DONE.lock"
    if lock.exists():
        results.append(("PASS", "TEST_EVAL_DONE.lock", lock.read_text().strip()[:120]))

    if args.weights_dir:
        for name in ("best.pt", "best.onnx"):
            p = Path(args.weights_dir) / name
            results.append(("PASS" if p.exists() else "FAIL", f"weights: {name}",
                            sha256_file(p)[:16] + "..." if p.exists() else "not found"))
    else:
        results.append(("WARN", "weights", "--weights-dir not given, weights not checked"))

    if (ROOT / ".git").exists():
        tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
        heavy = [t for t in tracked if t.endswith((".pt", ".onnx", ".zip"))]
        results.append(("FAIL" if heavy else "PASS", "no weights/zips tracked in git", ", ".join(heavy[:5])))

    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests/test_pipeline.py")],
                       cwd=ROOT, capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    results.append(("PASS" if r.returncode == 0 else "FAIL", "pytest tests/test_pipeline.py", tail))

    width = max(len(n) for _, n, _ in results)
    for s, n, d in results:
        print(f"[{s}] {n.ljust(width)}  {d}")
    fails = sum(s == "FAIL" for s, _, _ in results)
    print(f"\n{'RELEASE OK' if fails == 0 else f'{fails} CHECK(S) FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
