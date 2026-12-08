"""
Membangun Dataset Terstruktur Auto-ASPECTS untuk seluruh 112 Studi Pasien CPAISD:
1. Preprocessing + Skull Stripping + Head Alignment
2. Pemilihan otomatis slice BGL & SGL + Deformable Registration Atlas ASPECTS-281 (sesuai usia)
3. Menyimpan cache 2.5D slab (.npz) untuk training 2D/2.5D U-Net & Viewer cepat
4. Mengekstrak fitur Radiomics & Hemispheric Asymmetry (Kiri vs Kanan) untuk 20 ROI
   (10 regio Kanan + 10 regio Kiri = 2.240 baris regio) ke aspects_radiomics_dataset.csv
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from aspects_preprocessing import ASPECTS_REGION_NAMES, load_and_preprocess_study
from aspects_registration import (
    AspectsAtlasBank,
    register_atlas_to_slice,
    render_3panel_aspects,
    select_bgl_sgl_slices,
)

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "Dataset" / "dataset"
ATLAS_DIR = PROJECT_DIR / "labelled" / "ASPECTS-281"
OUT_DIR = PROJECT_DIR / "processed_aspects"
CACHE_DIR = OUT_DIR / "cache"
VIS_DIR = OUT_DIR / "visualizations"

_ATLAS_BANK: AspectsAtlasBank | None = None


def _get_atlas() -> AspectsAtlasBank:
    global _ATLAS_BANK
    if _ATLAS_BANK is None:
        _ATLAS_BANK = AspectsAtlasBank(ATLAS_DIR)
    return _ATLAS_BANK


def _extract_slab(arr_3d: np.ndarray, center_idx: int) -> np.ndarray:
    n = arr_3d.shape[0]
    idxs = [max(0, center_idx - 1), center_idx, min(n - 1, center_idx + 1)]
    return arr_3d[idxs]


def _compute_roi_stats(
    brain_center: np.ndarray,
    brain_slab: np.ndarray,
    grad_mag: np.ndarray,
    local_std: np.ndarray,
    roi_mask: np.ndarray,
) -> dict[str, float]:
    """Menghitung fitur intensitas HU & tekstur radiomics pada 1 ROI regio ASPECTS."""
    vals = brain_center[roi_mask]
    # Filter piksel tepi bernilai 0 (CSF murni ekstrem/background) hanya jika cukup piksel parenkim
    paren = vals[vals > 3.0]
    if len(paren) < 15:
        paren = vals if len(vals) > 0 else np.zeros(5, dtype=np.float32)

    p10, p25, p50, p75, p90 = np.percentile(paren, [10, 25, 50, 75, 90])
    mean_hu = float(np.mean(paren))
    std_hu = float(np.std(paren))
    skew_hu = float(stats.skew(paren)) if len(paren) > 8 and std_hu > 1e-4 else 0.0
    kurt_hu = float(stats.kurtosis(paren)) if len(paren) > 8 and std_hu > 1e-4 else 0.0

    # Fraksi hipodensitas dini (indikator utama edema sitotoksik iskemik pada NCCT)
    hypo_22 = float(np.mean(paren < 22.0))
    hypo_26 = float(np.mean(paren < 26.0))
    hypo_30 = float(np.mean(paren < 30.0))
    hypo_34 = float(np.mean(paren < 34.0))

    # Rata-rata HU pada slab 3-slice (2.5D) untuk meredam noise kuantum CT
    slab_vals = brain_slab[:, roi_mask]
    slab_paren = slab_vals[slab_vals > 3.0]
    slab_mean = float(np.mean(slab_paren)) if len(slab_paren) > 0 else mean_hu
    slab_p25 = float(np.percentile(slab_paren, 25)) if len(slab_paren) > 0 else float(p25)

    # Fitur tekstur (hilangnya diferensiasi substansia grisea-alba / cortico-medullary dedifferentiation)
    g_mean = float(np.mean(grad_mag[roi_mask])) if np.any(roi_mask) else 0.0
    lstd_mean = float(np.mean(local_std[roi_mask])) if np.any(roi_mask) else 0.0

    return {
        "hu_mean": mean_hu,
        "hu_std": std_hu,
        "hu_p10": float(p10),
        "hu_p25": float(p25),
        "hu_median": float(p50),
        "hu_p75": float(p75),
        "hu_p90": float(p90),
        "hu_iqr": float(p75 - p25),
        "hu_skew": skew_hu,
        "hu_kurt": kurt_hu,
        "hypo_22": hypo_22,
        "hypo_26": hypo_26,
        "hypo_30": hypo_30,
        "hypo_34": hypo_34,
        "slab_hu_mean": slab_mean,
        "slab_hu_p25": slab_p25,
        "grad_mean": g_mean,
        "local_std_mean": lstd_mean,
        "roi_pixels": int(np.count_nonzero(roi_mask)),
    }


def _texture_maps(brain_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = np.gradient(brain_img)
    grad_mag = np.hypot(gx, gy).astype(np.float32)
    mu = ndimage.uniform_filter(brain_img, size=5)
    mu2 = ndimage.uniform_filter(brain_img * brain_img, size=5)
    local_std = np.sqrt(np.maximum(mu2 - mu * mu, 0.0)).astype(np.float32)
    return grad_mag, local_std


def process_single_study(row_dict: dict) -> list[dict]:
    atlas = _get_atlas()
    uid = str(row_dict["name"])
    part = str(row_dict["part"])
    age = row_dict["age"]
    study_dir = DATASET_DIR / part / uid

    study = load_and_preprocess_study(study_dir)
    bgl_a_img, bgl_a_lbl, age_grp = atlas.get(age, "BGL")
    sgl_a_img, sgl_a_lbl, _ = atlas.get(age, "SGL")

    bgl_idx, sgl_idx = select_bgl_sgl_slices(study, (bgl_a_img, bgl_a_lbl), (sgl_a_img, sgl_a_lbl))

    bgl_brain = study["brain_slices"][bgl_idx]
    bgl_mask = study["brain_masks"][bgl_idx]
    sgl_brain = study["brain_slices"][sgl_idx]
    sgl_mask = study["brain_masks"][sgl_idx]

    _, reg_bgl_lbl = register_atlas_to_slice(bgl_a_img, bgl_a_lbl, bgl_brain, bgl_mask)
    _, reg_sgl_lbl = register_atlas_to_slice(sgl_a_img, sgl_a_lbl, sgl_brain, sgl_mask)

    bgl_brain_slab = _extract_slab(study["brain_slices"], bgl_idx)
    sgl_brain_slab = _extract_slab(study["brain_slices"], sgl_idx)
    bgl_raw_slab = np.clip(_extract_slab(study["aligned_raw_hu"], bgl_idx), -200.0, 400.0).astype(np.float16)
    sgl_raw_slab = np.clip(_extract_slab(study["aligned_raw_hu"], sgl_idx), -200.0, 400.0).astype(np.float16)
    bgl_lesion_slab = _extract_slab(study["lesion_masks"], bgl_idx).astype(np.uint8)
    sgl_lesion_slab = _extract_slab(study["lesion_masks"], sgl_idx).astype(np.uint8)

    # Simpan cache .npz per pasien
    np.savez_compressed(
        CACHE_DIR / f"{uid}.npz",
        part=part,
        age_group=age_grp,
        bgl_idx=bgl_idx,
        sgl_idx=sgl_idx,
        bgl_slice_name=study["slice_names"][bgl_idx],
        sgl_slice_name=study["slice_names"][sgl_idx],
        angle_deg=study["alignment"]["angle_deg"],
        cy=study["alignment"]["cy"],
        cx=study["alignment"]["cx"],
        bgl_brain_slab=bgl_brain_slab.astype(np.float16),
        sgl_brain_slab=sgl_brain_slab.astype(np.float16),
        bgl_raw_slab=bgl_raw_slab,
        sgl_raw_slab=sgl_raw_slab,
        bgl_lesion_slab=bgl_lesion_slab,
        sgl_lesion_slab=sgl_lesion_slab,
        bgl_aspects_lbl=reg_bgl_lbl,
        sgl_aspects_lbl=reg_sgl_lbl,
    )

    # Ekstrak fitur Radiomics & Asimetri Kiri-Kanan untuk 10 regio x 2 hemisfer
    bgl_grad, bgl_lstd = _texture_maps(bgl_brain)
    sgl_grad, sgl_lstd = _texture_maps(sgl_brain)

    H, W = bgl_brain.shape
    mid_x = W // 2
    hemispheres = {
        "R": np.arange(W)[None, :] < mid_x,   # Kanan Pasien (sisi kiri citra)
        "L": np.arange(W)[None, :] >= mid_x,  # Kiri Pasien (sisi kanan citra)
    }

    # Hitung statistik semua (hemisphere, region_id) terlebih dahulu
    raw_stats: dict[tuple[str, int], dict] = {}
    gt_stats: dict[tuple[str, int], dict] = {}

    for reg_id in range(1, 11):
        is_bgl = reg_id <= 7
        level = "BGL" if is_bgl else "SGL"
        lbl_map = reg_bgl_lbl if is_bgl else reg_sgl_lbl
        b_center = bgl_brain if is_bgl else sgl_brain
        b_slab = bgl_brain_slab if is_bgl else sgl_brain_slab
        g_map = bgl_grad if is_bgl else sgl_grad
        ls_map = bgl_lstd if is_bgl else sgl_lstd
        les_slab = bgl_lesion_slab if is_bgl else sgl_lesion_slab
        les_center = les_slab[1]

        for hemi, h_mask in hemispheres.items():
            roi = (lbl_map == reg_id) & h_mask
            n_px = max(int(np.count_nonzero(roi)), 1)
            st = _compute_roi_stats(b_center, b_slab, g_map, ls_map, roi)
            st["level"] = level
            raw_stats[(hemi, reg_id)] = st

            # Ground truth CTP overlap di slice tengah & slab 3-slice
            core_center_frac = float(np.count_nonzero((les_center == 1) & roi)) / n_px
            les_center_frac = float(np.count_nonzero((les_center > 0) & roi)) / n_px
            core_slab_any = np.any(les_slab == 1, axis=0)
            les_slab_any = np.any(les_slab > 0, axis=0)
            core_slab_frac = float(np.count_nonzero(core_slab_any & roi)) / n_px
            les_slab_frac = float(np.count_nonzero(les_slab_any & roi)) / n_px

            gt_stats[(hemi, reg_id)] = {
                "core_center_frac": core_center_frac,
                "lesion_center_frac": les_center_frac,
                "core_slab_frac": core_slab_frac,
                "lesion_slab_frac": les_slab_frac,
            }

    # Hitung agregat asimetri hemisfer global (konteks MCA seluruh sisi R vs L)
    hemi_mean_hu = {
        h: float(np.mean([raw_stats[(h, r)]["slab_hu_mean"] for r in range(1, 11)]))
        for h in ("R", "L")
    }

    records = []
    for reg_id in range(1, 11):
        for hemi in ("R", "L"):
            contra = "L" if hemi == "R" else "R"
            ipsi_s = raw_stats[(hemi, reg_id)]
            con_s = raw_stats[(contra, reg_id)]
            gt = gt_stats[(hemi, reg_id)]

            rec = {
                "study_uid": uid,
                "part": part,
                "manufacturer": row_dict["manufacturer"],
                "device": row_dict["device"],
                "age": row_dict["age"],
                "age_group": age_grp,
                "sex": row_dict["sex"],
                "nihss": row_dict["nihss"],
                "onset_time": row_dict["time"],
                "hemisphere": hemi,
                "level": ipsi_s["level"],
                "region_id": reg_id,
                "region_name": ASPECTS_REGION_NAMES[reg_id],
                "bgl_slice": study["slice_names"][bgl_idx],
                "sgl_slice": study["slice_names"][sgl_idx],
                "roi_pixels": ipsi_s["roi_pixels"],
                # Fitur Ipsilateral
                "hu_mean": ipsi_s["hu_mean"],
                "hu_std": ipsi_s["hu_std"],
                "hu_p10": ipsi_s["hu_p10"],
                "hu_p25": ipsi_s["hu_p25"],
                "hu_median": ipsi_s["hu_median"],
                "hu_p75": ipsi_s["hu_p75"],
                "hu_p90": ipsi_s["hu_p90"],
                "hu_iqr": ipsi_s["hu_iqr"],
                "hu_skew": ipsi_s["hu_skew"],
                "hu_kurt": ipsi_s["hu_kurt"],
                "hypo_22": ipsi_s["hypo_22"],
                "hypo_26": ipsi_s["hypo_26"],
                "hypo_30": ipsi_s["hypo_30"],
                "hypo_34": ipsi_s["hypo_34"],
                "slab_hu_mean": ipsi_s["slab_hu_mean"],
                "slab_hu_p25": ipsi_s["slab_hu_p25"],
                "grad_mean": ipsi_s["grad_mean"],
                "local_std_mean": ipsi_s["local_std_mean"],
                # Fitur Asimetri Kiri-Kanan (Ipsilateral vs Contralateral Mirror Region)
                "asym_hu_diff": ipsi_s["hu_mean"] - con_s["hu_mean"],
                "asym_hu_ratio": ipsi_s["hu_mean"] / (con_s["hu_mean"] + 1e-4),
                "asym_slab_hu_diff": ipsi_s["slab_hu_mean"] - con_s["slab_hu_mean"],
                "asym_slab_p25_diff": ipsi_s["slab_hu_p25"] - con_s["slab_hu_p25"],
                "asym_median_diff": ipsi_s["hu_median"] - con_s["hu_median"],
                "asym_p25_diff": ipsi_s["hu_p25"] - con_s["hu_p25"],
                "asym_p10_diff": ipsi_s["hu_p10"] - con_s["hu_p10"],
                "asym_std_diff": ipsi_s["hu_std"] - con_s["hu_std"],
                "asym_hypo26_diff": ipsi_s["hypo_26"] - con_s["hypo_26"],
                "asym_hypo30_diff": ipsi_s["hypo_30"] - con_s["hypo_30"],
                "asym_hypo34_diff": ipsi_s["hypo_34"] - con_s["hypo_34"],
                "asym_grad_diff": ipsi_s["grad_mean"] - con_s["grad_mean"],
                "asym_lstd_diff": ipsi_s["local_std_mean"] - con_s["local_std_mean"],
                "hemi_global_hu_diff": hemi_mean_hu[hemi] - hemi_mean_hu[contra],
                # Ground truth CTP
                "core_center_frac": gt["core_center_frac"],
                "lesion_center_frac": gt["lesion_center_frac"],
                "core_slab_frac": gt["core_slab_frac"],
                "lesion_slab_frac": gt["lesion_slab_frac"],
            }
            records.append(rec)

    return records


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    summary_df = pd.read_csv(DATASET_DIR / "summary.csv")
    rows = summary_df.to_dict(orient="records")
    print(f"Memproses {len(rows)} studi pasien CPAISD dengan 8 worker paralel...")

    t0 = time.time()
    all_records: list[dict] = []
    done = 0

    with ProcessPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(process_single_study, r): r["name"] for r in rows}
        for fut in as_completed(futures):
            uid = futures[fut]
            recs = fut.result()
            all_records.extend(recs)
            done += 1
            if done % 16 == 0 or done == len(rows):
                elapsed = time.time() - t0
                print(f"  [{done:3d}/{len(rows)}] selesai ({elapsed:.1f}s)")

    df = pd.DataFrame(all_records)
    df.sort_values(["part", "study_uid", "hemisphere", "region_id"], inplace=True)
    csv_path = OUT_DIR / "aspects_radiomics_dataset.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nDataset Radiomics tersimpan: {csv_path} ({len(df)} baris)")

    # Buat contoh visualisasi 3-panel untuk 1 studi dari tiap split (train, val, test)
    for sp in ("train", "val", "test"):
        sp_uids = summary_df[summary_df["part"] == sp]["name"].tolist()
        if not sp_uids:
            continue
        uid = sp_uids[0]
        age = summary_df[summary_df["name"] == uid].iloc[0]["age"]
        c = np.load(CACHE_DIR / f"{uid}.npz")
        grp = str(c["age_group"])
        render_3panel_aspects(
            c["bgl_brain_slab"][1].astype(np.float32),
            c["bgl_aspects_lbl"],
            f"BGL ({sp}) - Age {age} [Atlas {grp}]",
            VIS_DIR / f"sample_{sp}_BGL.png",
            lesion_mask=c["bgl_lesion_slab"][1],
        )
        render_3panel_aspects(
            c["sgl_brain_slab"][1].astype(np.float32),
            c["sgl_aspects_lbl"],
            f"SGL ({sp}) - Age {age} [Atlas {grp}]",
            VIS_DIR / f"sample_{sp}_SGL.png",
            lesion_mask=c["sgl_lesion_slab"][1],
        )
    print(f"Contoh visualisasi 3 panel disimpan di: {VIS_DIR}")


if __name__ == "__main__":
    main()
