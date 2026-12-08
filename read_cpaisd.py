"""
Program Python untuk membaca dan memvisualisasikan citra CT & mask segmentasi
dari dataset CPAISD (Core-Penumbra Acute Ischemic Stroke Dataset).

Penggunaan:
    python read_cpaisd.py
    python read_cpaisd.py --split train --save preview_sample.png
    python read_cpaisd.py --split val --study <study_uid> --slice 00045
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Path default ke folder dataset (relatif terhadap lokasi script ini)
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "Dataset" / "dataset"


def apply_ct_window(image_hu: np.ndarray, window_center: float, window_width: float) -> np.ndarray:
    """Konversi nilai Hounsfield Unit (HU) ke rentang [0, 1] sesuai CT window."""
    low = window_center - window_width / 2.0
    high = window_center + window_width / 2.0
    windowed = np.clip(image_hu, low, high)
    return (windowed - low) / (high - low)


def load_slice(slice_dir: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Membaca 1 slice (image.npz, mask.npz, metadata.json)."""
    image = np.load(slice_dir / "image.npz")["image"]
    mask = np.load(slice_dir / "mask.npz")["mask"]
    with open(slice_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return image, mask, meta


def load_study_volume(study_dir: Path) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """
    Membaca seluruh slice 1 pasien menjadi volume 3D (D, H, W),
    diurutkan berdasarkan slice_location.
    """
    slice_dirs = sorted(p for p in study_dir.iterdir() if p.is_dir())
    records = []
    for sdir in slice_dirs:
        img, msk, meta = load_slice(sdir)
        loc = meta.get("slice_location", float(sdir.name))
        records.append((loc, img, msk))

    records.sort(key=lambda x: x[0])
    locations = [r[0] for r in records]
    volume_img = np.stack([r[1] for r in records], axis=0)
    volume_msk = np.stack([r[2] for r in records], axis=0)
    return volume_img, volume_msk, locations


def find_lesion_slice(split_dir: Path, study_uid: str | None = None) -> tuple[str, Path]:
    """Mencari slice yang memiliki lesi stroke (core/penumbra) terbanyak pada studi terpilih."""
    if study_uid is None:
        study_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())
    else:
        study_dirs = [split_dir / study_uid]

    best_slice = None
    best_study = None
    best_pixels = -1

    for s_dir in study_dirs:
        slice_dirs = sorted(p for p in s_dir.iterdir() if p.is_dir())
        for sl_dir in slice_dirs:
            mask = np.load(sl_dir / "mask.npz")["mask"]
            lesion_pixels = int(np.sum(mask > 0))
            if lesion_pixels > best_pixels:
                best_pixels = lesion_pixels
                best_slice = sl_dir
                best_study = s_dir.name
        if best_pixels > 0:
            break

    if best_slice is None or best_study is None:
        raise FileNotFoundError(f"Tidak ditemukan slice pada {split_dir}")
    return best_study, best_slice


def create_overlay(gray_img: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay mask segmentasi (1=Core merah, 2=Penumbra kuning) di atas citra CT grayscale."""
    rgb = np.stack([gray_img, gray_img, gray_img], axis=-1).copy()

    # Label 1 = Ischemic Core (Merah), Label 2 = Penumbra (Kuning)
    colors = {
        1: np.array([1.0, 0.15, 0.15]),  # Merah (Core)
        2: np.array([1.0, 0.85, 0.10]),  # Kuning (Penumbra)
    }
    for label, color in colors.items():
        region = mask == label
        if np.any(region):
            rgb[region] = (1 - alpha) * rgb[region] + alpha * color

    return np.clip(rgb, 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description="Baca & visualisasikan citra CT dataset CPAISD.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--study", type=str, default=None, help="Study UID spesifik (opsional)")
    parser.add_argument("--slice", type=str, default=None, help="Nama folder slice, mis. 00045 (opsional)")
    parser.add_argument("--save", type=Path, default=None, help="Simpan visualisasi ke file PNG (opsional)")
    args = parser.parse_args()

    split_dir = args.dataset_dir / args.split
    summary_df = pd.read_csv(args.dataset_dir / "summary.csv")

    if args.study and args.slice:
        study_uid = args.study
        slice_dir = split_dir / study_uid / args.slice
    else:
        study_uid, slice_dir = find_lesion_slice(split_dir, args.study)

    image_hu, mask, slice_meta = load_slice(slice_dir)

    # Ambil info klinis dari summary.csv
    row = summary_df[summary_df["name"] == study_uid]
    info_str = ""
    if not row.empty:
        r = row.iloc[0]
        info_str = (
            f"Device: {r['device']} | Age: {r['age']} | Sex: {r['sex']} | "
            f"NIHSS: {r['nihss']} | Onset: {r['time']}h"
        )

    unique_labels, counts = np.unique(mask, return_counts=True)
    label_stats = dict(zip(unique_labels.tolist(), counts.tolist()))

    print(f"Split          : {args.split}")
    print(f"Study UID      : {study_uid}")
    print(f"Slice          : {slice_dir.name} (location: {slice_meta.get('slice_location')})")
    print(f"Image shape    : {image_hu.shape}, dtype: {image_hu.dtype}")
    print(f"HU range       : [{image_hu.min():.1f}, {image_hu.max():.1f}]")
    print(f"Mask pixels    : {label_stats}  (0=BG, 1=Core, 2=Penumbra)")
    if info_str:
        print(f"Clinical info  : {info_str}")

    # Terapkan CT Windowing
    brain_win = apply_ct_window(image_hu, window_center=40, window_width=80)
    stroke_win = apply_ct_window(image_hu, window_center=40, window_width=40)
    overlay = create_overlay(brain_win, mask)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(brain_win, cmap="gray")
    axes[0].set_title("NCCT - Brain Window (W:80, L:40)")
    axes[0].axis("off")

    axes[1].imshow(stroke_win, cmap="gray")
    axes[1].set_title("NCCT - Stroke Window (W:40, L:40)")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay Mask (Merah=Core, Kuning=Penumbra)")
    axes[2].axis("off")

    fig.suptitle(f"CPAISD ({args.split}) | Slice {slice_dir.name}\n{info_str}", fontsize=11)
    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"Visualisasi disimpan ke: {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
