"""
Merapikan hasil preprocessing & registrasi menjadi struktur folder per pasien:
processed_aspects/patients/<split>/<study_uid>/{BGL, SGL}/
  - brain_skull_stripped.png
  - aspects_labels.png
  - overlay_3panel.png
  - data.npz
Serta membuat tabel indeks ringkas: processed_aspects/bgl_sgl_index.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from aspects_registration import colorize_aspects_labels

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "Dataset" / "dataset"
OUT_DIR = PROJECT_DIR / "processed_aspects"
CACHE_DIR = OUT_DIR / "cache"
PATIENTS_DIR = OUT_DIR / "patients"


def _save_png(arr_float01: np.ndarray, path: Path):
    img_u8 = np.clip(arr_float01 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(img_u8).save(path)


def _make_3panel_rgb(brain: np.ndarray, lbl: np.ndarray, alpha: float = 0.60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    norm_gray = np.clip(brain / 65.0, 0.0, 1.0)
    gray_rgb = np.stack([norm_gray, norm_gray, norm_gray], axis=-1)
    lbl_rgb = colorize_aspects_labels(lbl)
    overlay = gray_rgb.copy()
    fg = lbl > 0
    overlay[fg] = (1.0 - alpha) * gray_rgb[fg] + alpha * lbl_rgb[fg]
    panel3 = np.concatenate([gray_rgb, lbl_rgb, overlay], axis=1)
    return gray_rgb, lbl_rgb, panel3


def main():
    summary_df = pd.read_csv(DATASET_DIR / "summary.csv")
    index_rows = []

    for _, row in summary_df.iterrows():
        uid = str(row["name"])
        part = str(row["part"])
        cache_path = CACHE_DIR / f"{uid}.npz"
        if not cache_path.exists():
            continue

        c = np.load(cache_path)
        pat_dir = PATIENTS_DIR / part / uid
        bgl_dir = pat_dir / "BGL"
        sgl_dir = pat_dir / "SGL"
        bgl_dir.mkdir(parents=True, exist_ok=True)
        sgl_dir.mkdir(parents=True, exist_ok=True)

        bgl_slice = str(c["bgl_slice_name"])
        sgl_slice = str(c["sgl_slice_name"])
        age_grp = str(c["age_group"])

        info = {
            "study_uid": uid,
            "split": part,
            "age": str(row["age"]),
            "age_group_atlas": age_grp,
            "sex": str(row["sex"]),
            "device": str(row["device"]),
            "nihss": str(row["nihss"]),
            "onset_time": str(row["time"]),
            "head_tilt_corrected_deg": round(float(c["angle_deg"]), 2),
            "BGL_slice": bgl_slice,
            "SGL_slice": sgl_slice,
        }
        with open(pat_dir / "info.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)

        for lv, out_sub in [("bgl", bgl_dir), ("sgl", sgl_dir)]:
            brain = c[f"{lv}_brain_slab"][1].astype(np.float32)
            lbl = c[f"{lv}_aspects_lbl"]
            gray_rgb, lbl_rgb, panel3 = _make_3panel_rgb(brain, lbl)

            _save_png(gray_rgb, out_sub / "brain_skull_stripped.png")
            _save_png(lbl_rgb, out_sub / "aspects_labels.png")
            _save_png(panel3, out_sub / "overlay_3panel.png")

            np.savez_compressed(
                out_sub / "data.npz",
                slice_name=str(c[f"{lv}_slice_name"]),
                brain_slab=c[f"{lv}_brain_slab"],
                raw_hu_slab=c[f"{lv}_raw_slab"],
                lesion_slab=c[f"{lv}_lesion_slab"],
                aspects_lbl=lbl,
            )

        index_rows.append(
            {
                "split": part,
                "study_uid": uid,
                "age": row["age"],
                "age_group": age_grp,
                "sex": row["sex"],
                "device": row["device"],
                "BGL_slice": bgl_slice,
                "SGL_slice": sgl_slice,
                "patient_folder": str(pat_dir.relative_to(PROJECT_DIR)),
            }
        )

    idx_df = pd.DataFrame(index_rows).sort_values(["split", "study_uid"])
    idx_path = OUT_DIR / "bgl_sgl_index.csv"
    idx_df.to_csv(idx_path, index=False)
    print(f"Selesai merapikan {len(idx_df)} folder pasien ke: {PATIENTS_DIR}")
    print(f"Tabel indeks BGL/SGL tersimpan di: {idx_path}")


if __name__ == "__main__":
    main()
