"""
Training & Evaluasi 2D Multi-Window U-Net (PyTorch FP16) untuk Segmentasi Lesi Stroke
& Perhitungan Auto-ASPECTS (0-10) — Dioptimalkan untuk GPU RTX 3050 (4GB VRAM).

Input (4 channel, resolusi 256x256):
  Ch 0: Brain Window (W:80, L:40) pada slice tengah
  Ch 1: Stroke Window (W:40, L:40) pada slice tengah
  Ch 2: Brain Window slice z-1 (konteks 2.5D)
  Ch 3: Brain Window slice z+1 (konteks 2.5D)

Target:
  Mask biner Ischemic Core (mask == 1) atau Total Ischemia (mask > 0).

Jalankan di terminal:
  python3 train_unet_aspects.py --epochs 35 --batch-size 8
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import ndimage
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJECT_DIR / "processed_aspects"
CACHE_DIR = OUT_DIR / "cache"
MODEL_DIR = OUT_DIR / "models"


def _ct_win(hu: np.ndarray, ww: float, wl: float) -> np.ndarray:
    low = wl - ww / 2.0
    high = wl + ww / 2.0
    return np.clip((hu - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _resize_2d(arr: np.ndarray, size: int, order: int = 1) -> np.ndarray:
    zh = size / arr.shape[0]
    zw = size / arr.shape[1]
    return ndimage.zoom(arr, (zh, zw), order=order)


class CPAISDSlabDataset(Dataset):
    """Dataset 2.5D Multi-Window dari cache BGL & SGL seluruh pasien CPAISD."""

    def __init__(self, uids: list[str], target_mode: str = "core", img_size: int = 256, augment: bool = False):
        self.samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, str, str]] = []
        self.augment = augment

        for uid in uids:
            c = np.load(CACHE_DIR / f"{uid}.npz")
            for level, b_key, l_key, a_key in [
                ("BGL", "bgl_brain_slab", "bgl_lesion_slab", "bgl_aspects_lbl"),
                ("SGL", "sgl_brain_slab", "sgl_lesion_slab", "sgl_aspects_lbl"),
            ]:
                slab = c[b_key].astype(np.float32)  # (3, 512, 512), 0..80 HU skull-stripped
                les = c[l_key][1]                   # (512, 512)
                asp = c[a_key]                      # (512, 512)

                ch0 = _ct_win(slab[1], 80.0, 40.0)
                ch1 = _ct_win(slab[1], 40.0, 40.0)
                ch2 = _ct_win(slab[0], 80.0, 40.0)
                ch3 = _ct_win(slab[2], 80.0, 40.0)
                x = np.stack([_resize_2d(ch, img_size, 1) for ch in (ch0, ch1, ch2, ch3)], axis=0)

                if target_mode == "core":
                    y_full = (les == 1).astype(np.float32)
                else:
                    y_full = (les > 0).astype(np.float32)
                y = (_resize_2d(y_full, img_size, 0) > 0.5).astype(np.float32)[None, ...]
                asp_r = _resize_2d(asp, img_size, 0).astype(np.uint8)
                self.samples.append((x, y, asp_r, uid, level))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        x, y, asp, uid, level = self.samples[idx]
        x = x.copy()
        y = y.copy()
        if self.augment:
            # Horizontal flip (anatomis otak simetris kiri-kanan)
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1].copy()
                y = y[:, :, ::-1].copy()
            # Slight intensity jitter
            if np.random.rand() < 0.5:
                scale = np.random.uniform(0.92, 1.08)
                shift = np.random.uniform(-0.04, 0.04)
                x = np.clip(x * scale + shift, 0.0, 1.0)
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(asp), uid, level


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet2D(nn.Module):
    """2D U-Net ringan (base=32) yang hemat VRAM (<1.5GB di FP16 pada RTX 3050)."""

    def __init__(self, in_ch: int = 4, base: int = 32):
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.enc4(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class DiceBCELoss(nn.Module):
    def __init__(self, pos_weight: float = 4.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        pw = torch.tensor([self.pos_weight], device=logits.device)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2, 3))
        dice = (2.0 * inter + 1.0) / (probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1.0)
        return 0.5 * bce + 0.5 * (1.0 - dice.mean())


@torch.no_grad()
def evaluate_unet(model: nn.Module, loader: DataLoader, device: torch.device, overlap_thr: float = 0.10) -> dict:
    model.eval()
    dices = []
    # Akumulasi skor ASPECTS per (study_uid, hemisphere)
    hemi_true: dict[tuple[str, str], int] = {}
    hemi_pred: dict[tuple[str, str], int] = {}

    for x, y, asp, uids, _levels in loader:
        x = x.to(device)
        probs = torch.sigmoid(model(x)).cpu().numpy()[:, 0]
        preds = (probs >= 0.5).astype(np.uint8)
        gts = y.numpy()[:, 0].astype(np.uint8)
        asps = asp.numpy()

        for i in range(len(uids)):
            uid = uids[i]
            p, g, a = preds[i], gts[i], asps[i]
            inter = np.count_nonzero(p & g)
            denom = np.count_nonzero(p) + np.count_nonzero(g)
            if denom > 0:
                dices.append(2.0 * inter / denom)

            mid_x = a.shape[1] // 2
            for reg_id in np.unique(a):
                if reg_id == 0:
                    continue
                for hemi, sl_x in [("R", slice(0, mid_x)), ("L", slice(mid_x, a.shape[1]))]:
                    roi = a[:, sl_x] == reg_id
                    n_px = np.count_nonzero(roi)
                    if n_px < 10:
                        continue
                    key = (uid, hemi)
                    hemi_true.setdefault(key, 0)
                    hemi_pred.setdefault(key, 0)
                    if np.count_nonzero(g[:, sl_x] & roi) / n_px >= overlap_thr:
                        hemi_true[key] += 1
                    if np.count_nonzero(p[:, sl_x] & roi) / n_px >= overlap_thr:
                        hemi_pred[key] += 1

    keys = sorted(hemi_true.keys())
    asp_true = np.array([10 - hemi_true[k] for k in keys], dtype=float)
    asp_pred = np.array([10 - hemi_pred[k] for k in keys], dtype=float)
    mae = float(np.mean(np.abs(asp_true - asp_pred))) if len(keys) > 0 else 0.0
    within_1 = float(np.mean(np.abs(asp_true - asp_pred) <= 1.0)) if len(keys) > 0 else 0.0
    triage_acc = float(np.mean((asp_true >= 6) == (asp_pred >= 6))) if len(keys) > 0 else 0.0
    mean_dice = float(np.mean(dices)) if dices else 0.0

    return {
        "mean_lesion_dice": round(mean_dice, 4),
        "hemisphere_aspects_mae": round(mae, 4),
        "hemisphere_within_1pt": round(within_1, 4),
        "triage_aspects_ge6_acc": round(triage_acc, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Train 2D Multi-Window U-Net Auto-ASPECTS (RTX 3050 FP16)")
    parser.add_argument("--target", choices=["core", "total_ischemia"], default="core")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=256)
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    summary_df = pd.read_csv(PROJECT_DIR / "Dataset" / "dataset" / "summary.csv")
    train_uids = summary_df[summary_df["part"] == "train"]["name"].tolist()
    val_uids = summary_df[summary_df["part"] == "val"]["name"].tolist()
    test_uids = summary_df[summary_df["part"] == "test"]["name"].tolist()

    print("Memuat dataset slab BGL/SGL ke RAM...")
    train_ds = CPAISDSlabDataset(train_uids, target_mode=args.target, img_size=args.img_size, augment=True)
    val_ds = CPAISDSlabDataset(val_uids, target_mode=args.target, img_size=args.img_size, augment=False)
    test_ds = CPAISDSlabDataset(test_uids, target_mode=args.target, img_size=args.img_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = UNet2D(in_ch=4, base=32).to(device)
    criterion = DiceBCELoss(pos_weight=4.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_mae = 1e9
    best_path = MODEL_DIR / f"unet_{args.target}_best.pt"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y, _, _, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * x.size(0)

        scheduler.step()
        train_loss = total_loss / len(train_ds)
        val_m = evaluate_unet(model, val_loader, device)

        if val_m["hemisphere_aspects_mae"] <= best_val_mae:
            best_val_mae = val_m["hemisphere_aspects_mae"]
            torch.save(
                {"model_state": model.state_dict(), "img_size": args.img_size, "target": args.target},
                best_path,
            )

        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | Loss={train_loss:.4f} | "
                f"Val Dice={val_m['mean_lesion_dice']:.3f} | Val ASPECTS MAE={val_m['hemisphere_aspects_mae']:.2f} "
                f"| Triage Acc={val_m['triage_aspects_ge6_acc']:.3f} ({time.time()-t0:.1f}s)"
            )

    # Evaluasi final pada Test Set menggunakan checkpoint terbaik
    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    val_final = evaluate_unet(model, val_loader, device)
    test_final = evaluate_unet(model, test_loader, device)

    report = {
        "model": "UNet2D (4-ch Multi-Window 2.5D, FP16)",
        "target": args.target,
        "epochs": args.epochs,
        "val": val_final,
        "test": test_final,
    }
    report_path = OUT_DIR / f"unet_{args.target}_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== HASIL FINAL 2D U-NET ===")
    print("Val :", val_final)
    print("Test:", test_final)
    print(f"Checkpoint disimpan: {best_path}")
    print(f"Laporan disimpan   : {report_path}")


if __name__ == "__main__":
    main()
