"""Track B: Lightweight MobileNetV3-Small RGB classifier for soiling cross-check.

Honest Claim Boundary:
- Trained on public close-up RGB solar panel photos (pythonafroz/solar-panel-images).
- UNVALIDATED at 18 m AGL drone RGB GSD. Used strictly as a non-downgrading advisory cross-check
  in inspect_panel.py ("possible soiling: clean, then re-survey to confirm").
"""
import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import kagglehub
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT / "splits"
RUNS_DIR = ROOT / "runs" / "track_b_rgb_mobilenetv3"
REPORTS_DIR = ROOT / "reports"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
CAVEAT_TEXT = (
    "Track B RGB classifier is trained on close-up ground photos (pythonafroz/solar-panel-images) "
    "and is unvalidated at 18 m AGL drone GSD. Never auto-downgrades thermal alerts."
)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_rgb_dataset_dir(data_dir_arg: str = None) -> Path:
    candidates = []
    if data_dir_arg:
        candidates.append(Path(data_dir_arg))
    candidates.extend([
        Path("/kaggle/input/solar-panel-images"),
        Path("/kaggle/input/datasets/pythonafroz/solar-panel-images"),
    ])
    base = next((p for p in candidates if p.exists()), None)
    if base is None:
        print("Downloading pythonafroz/solar-panel-images via kagglehub...", flush=True)
        base = Path(kagglehub.dataset_download("pythonafroz/solar-panel-images"))

    # Find the directory whose immediate subdirectories are image-bearing class folders
    best_dir, best_score = None, (0, 0)
    for dp, dirnames, _ in os.walk(base):
        dpp = Path(dp)
        cls_dirs = []
        total_imgs = 0
        for dn in sorted(dirnames):
            sub = dpp / dn
            cnt = sum(1 for f in sub.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
            if cnt > 0:
                cls_dirs.append(dn)
                total_imgs += cnt
        score = (len(cls_dirs), total_imgs)
        if len(cls_dirs) >= 2 and score > best_score:
            best_score = score
            best_dir = dpp

    if best_dir is None:
        raise FileNotFoundError(f"Could not locate class-structured RGB folders under {base}")
    return best_dir


def compute_dhash64(img_path: Path) -> Tuple[str, np.ndarray]:
    raw = img_path.read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    gray = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return md5, None
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    return md5, np.packbits(bits)


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build_leakfree_rgb_splits(dataset_dir: Path, seed: int = 42) -> Tuple[pd.DataFrame, List[str], dict]:
    """Deduplicate exact MD5 clones and group dHash near-duplicates before stratified splitting."""
    class_dirs = sorted(
        d for d in dataset_dir.iterdir()
        if d.is_dir() and any(f.is_file() and f.suffix.lower() in IMAGE_EXTS for f in d.iterdir())
    )
    class_names = [d.name for d in class_dirs]
    cls_to_id = {c: i for i, c in enumerate(class_names)}

    raw_recs = []
    for cdir in class_dirs:
        for f in sorted(cdir.iterdir()):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                raw_recs.append((str(f), cdir.name, cls_to_id[cdir.name]))

    seen_md5 = set()
    kept_recs = []
    hashes = []
    unreadable = 0
    md5_dups = 0
    for path_s, cname, cid in raw_recs:
        md5, dh = compute_dhash64(Path(path_s))
        if dh is None:
            unreadable += 1
            continue
        if md5 in seen_md5:
            md5_dups += 1
            continue
        seen_md5.add(md5)
        kept_recs.append({"img_path": path_s, "class_name": cname, "class_id": cid, "md5": md5})
        hashes.append(dh)

    h_arr = np.stack(hashes, axis=0)
    n = len(kept_recs)
    uf = UnionFind(n)
    near_dup_edges = 0
    for i in range(n):
        dists = POPCNT[h_arr[i:i + 1] ^ h_arr[i + 1:]].sum(axis=1)
        hits = np.where(dists <= 4)[0]
        for off in hits.tolist():
            uf.union(i, i + 1 + off)
            near_dup_edges += 1

    root_to_gid = {}
    for i, r in enumerate(kept_recs):
        rt = uf.find(i)
        if rt not in root_to_gid:
            root_to_gid[rt] = len(root_to_gid)
        r["group_id"] = root_to_gid[rt]

    df = pd.DataFrame(kept_recs)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    folds = np.zeros(len(df), dtype=int)
    for fi, (_, val_idx) in enumerate(sgkf.split(df, df["class_id"], df["group_id"])):
        folds[val_idx] = fi

    fold_map = {0: "test", 1: "val", 2: "train", 3: "train", 4: "train", 5: "train", 6: "train"}
    df["split"] = [fold_map[f] for f in folds]

    tr_g = set(df[df["split"] == "train"]["group_id"])
    va_g = set(df[df["split"] == "val"]["group_id"])
    te_g = set(df[df["split"] == "test"]["group_id"])
    assert len(tr_g & va_g) == 0 and len(tr_g & te_g) == 0 and len(va_g & te_g) == 0

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SPLITS_DIR / "rgb_splits.csv", index=False)

    audit = {
        "dataset_dir": str(dataset_dir),
        "raw_images": len(raw_recs),
        "unreadable_removed": unreadable,
        "exact_md5_dups_removed": md5_dups,
        "kept_images": len(df),
        "near_dup_groups": len(root_to_gid),
        "near_dup_edges_hamming_le_4": near_dup_edges,
        "zero_group_overlap_verified": True,
        "split_counts": {sp: int((df["split"] == sp).sum()) for sp in ("train", "val", "test")},
        "class_names": class_names,
        "per_class_counts": {c: int((df["class_name"] == c).sum()) for c in class_names},
    }
    return df, class_names, audit


class RGBPanelDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tfm):
        self.paths = df["img_path"].tolist()
        self.labels = df["class_id"].astype(int).tolist()
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.tfm(img), self.labels[idx]


def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys_true, ys_pred = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            preds = logits.argmax(dim=1).cpu().numpy()
            ys_true.extend(yb.numpy().tolist())
            ys_pred.extend(preds.tolist())
    macro_f1 = float(f1_score(ys_true, ys_pred, average="macro", zero_division=0))
    acc = float(np.mean(np.array(ys_true) == np.array(ys_pred))) if ys_true else 0.0
    return ys_true, ys_pred, macro_f1, acc


def main():
    ap = argparse.ArgumentParser(description="Train Track B MobileNetV3-Small RGB soiling classifier.")
    ap.add_argument("--data-dir", default=None, help="Optional local path to pythonafroz/solar-panel-images.")
    ap.add_argument("--model-name", default="mobilenetv3_small_100")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="0")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    ds_dir = resolve_rgb_dataset_dir(args.data_dir)
    df, class_names, split_audit = build_leakfree_rgb_splits(ds_dir, seed=args.seed)

    print("=== TRACK B RGB DATASET AUDIT ===")
    print(json.dumps(split_audit, indent=2), flush=True)

    # Verify timm model instantiation (no pretrained download needed in dry-run)
    net = timm.create_model(args.model_name, pretrained=not args.dry_run, num_classes=len(class_names))
    n_params = sum(p.numel() for p in net.parameters())
    print(f"Model: {args.model_name} | classes={len(class_names)} | params={n_params:,}", flush=True)

    if args.dry_run:
        print("Dry run complete. Exiting without training.")
        return

    dev_str = f"cuda:{args.device}" if torch.cuda.is_available() and str(args.device).lower() != "cpu" else "cpu"
    device = torch.device(dev_str)
    net = net.to(device)

    train_tfm = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)

    tr_loader = DataLoader(RGBPanelDataset(tr_df, train_tfm), batch_size=args.batch, shuffle=True, num_workers=2)
    va_loader = DataLoader(RGBPanelDataset(va_df, eval_tfm), batch_size=args.batch, shuffle=False, num_workers=2)
    te_loader = DataLoader(RGBPanelDataset(te_df, eval_tfm), batch_size=args.batch, shuffle=False, num_workers=2)

    # Inverse-frequency class weights for imbalanced RGB folders
    cls_counts = np.array([max(1, int((tr_df["class_id"] == c).sum())) for c in range(len(class_names))], dtype=np.float32)
    cls_weights = torch.tensor(cls_counts.sum() / (len(class_names) * cls_counts), dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=cls_weights)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = RUNS_DIR / "best_rgb.pt"

    t0 = time.time()
    best_val_f1 = -1.0
    best_epoch = 0

    for ep in range(1, args.epochs + 1):
        net.train()
        running_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(net(xb), yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)
        scheduler.step()

        _, _, val_f1, val_acc = evaluate_loader(net, va_loader, device)
        avg_loss = running_loss / max(len(tr_df), 1)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = ep
            # Save strictly PyTorch weights_only-safe native types for inspect_panel.py compatibility
            torch.save({
                "model_name": str(args.model_name),
                "class_names": [str(c) for c in class_names],
                "img_size": int(args.img_size),
                "best_epoch": int(best_epoch),
                "best_val_macro_f1": float(round(best_val_f1, 4)),
                "caveat": CAVEAT_TEXT,
                "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            }, str(best_ckpt_path))
        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            print(f"  Epoch {ep:02d}/{args.epochs} | train_loss={avg_loss:.4f} | val_acc={val_acc:.4f} | val_macro_F1={val_f1:.4f}", flush=True)

    # One-time held-out RGB test evaluation using best val checkpoint
    best_ckpt = torch.load(str(best_ckpt_path), map_location="cpu", weights_only=True)
    net.load_state_dict(best_ckpt["state_dict"])
    net.to(device)
    y_true, y_pred, test_f1, test_acc = evaluate_loader(net, te_loader, device)
    cls_rep = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))).tolist()

    eval_report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "caveat": CAVEAT_TEXT,
        "model_name": args.model_name,
        "checkpoint": str(best_ckpt_path),
        "elapsed_sec": round(time.time() - t0, 1),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "split_audit": split_audit,
        "test_classification_report": cls_rep,
        "test_confusion_matrix": cm,
    }
    out_json = REPORTS_DIR / "eval_track_b_rgb.json"
    out_json.write_text(json.dumps(eval_report, indent=2))
    print(f"\n=== TRACK B COMPLETE ({eval_report['elapsed_sec']}s) ===")
    print(f"Best val macro-F1: {best_val_f1:.4f} (ep {best_epoch}) | Held-out test acc={test_acc:.4f}, macro-F1={test_f1:.4f}")
    print(f"Saved checkpoint: {best_ckpt_path}")
    print(f"Saved report:     {out_json}")


if __name__ == "__main__":
    main()
