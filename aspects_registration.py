"""
Modul Pencarian Slice BGL/SGL Otomatis & Registrasi Deformable Atlas ASPECTS-281 ke Pasien CPAISD.

Fitur:
1. Memuat Atlas ASPECTS-281 sesuai kelompok usia pasien (10_29, 30_49, 50_69, 70_89).
2. Memilih slice BGL (Basal Ganglia Level) dan SGL (Supraganglionic Level) secara otomatis
   dari volume NCCT pasien menggunakan kombinasi pencocokan anatomi ventrikel/CSF & NCC.
3. Registrasi 2 tahap (Bounding-Box Affine + Smooth Thirion Demons Deformable Registration)
   untuk memetakan 10 regio ASPECTS (1-7 di BGL, 8-10 di SGL) secara presisi ke otak pasien.
4. Visualisasi 3 panel persis seperti referensi Atlas ASPECTS-281.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from aspects_preprocessing import (
    ASPECTS_REGION_NAMES,
    load_and_preprocess_study,
    map_age_to_group,
    read_nifti_2d,
)

# Palet warna RGB [0..1] persis seperti referensi visualisasi ASPECTS-281
ASPECTS_COLORS = {
    1: np.array([0.12, 0.12, 0.68]),  # C  - Dark Royal Blue
    2: np.array([0.05, 0.55, 0.90]),  # L  - Sky Blue
    3: np.array([0.00, 0.42, 0.55]),  # IC - Teal Blue
    4: np.array([0.05, 0.85, 0.12]),  # I  - Bright Green
    5: np.array([0.78, 0.78, 0.78]),  # M1 - Light Grey
    6: np.array([0.95, 0.08, 0.08]),  # M2 - Red
    7: np.array([0.95, 0.90, 0.08]),  # M3 - Yellow
    8: np.array([0.78, 0.78, 0.78]),  # M4 - Light Grey
    9: np.array([0.95, 0.08, 0.08]),  # M5 - Red
    10: np.array([0.95, 0.90, 0.08]),  # M6 - Yellow
}


class AspectsAtlasBank:
    """Cache seluruh template citra & label Atlas ASPECTS-281 untuk 4 kelompok usia."""

    def __init__(self, atlas_dir: Path):
        self.atlas_dir = atlas_dir
        self.cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        for age_grp in ("10_29", "30_49", "50_69", "70_89"):
            for level in ("BGL", "SGL"):
                img, _ = read_nifti_2d(atlas_dir / f"{level}_image_{age_grp}.nii.gz")
                lbl, _ = read_nifti_2d(atlas_dir / f"{level}_label_{age_grp}.nii.gz")
                self.cache[(age_grp, level)] = (img.astype(np.float32), lbl.astype(np.uint8))

    def get(self, age_val, level: str) -> tuple[np.ndarray, np.ndarray, str]:
        grp = map_age_to_group(age_val)
        img, lbl = self.cache[(grp, level)]
        return img, lbl, grp


def _mask_bbox(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.where(mask)
    if len(ys) < 50:
        return 0.0, float(mask.shape[0] - 1), 0.0, float(mask.shape[1] - 1)
    y0, y1 = np.percentile(ys, [0.5, 99.5])
    x0, x1 = np.percentile(xs, [0.5, 99.5])
    return float(y0), float(y1), float(x0), float(x1)


def affine_fit_atlas_to_slice(
    atlas_img: np.ndarray,
    atlas_lbl: np.ndarray,
    target_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transformasi skala + translasi 2D agar bounding-box otak Atlas pas ke otak pasien."""
    H, W = target_mask.shape
    ay0, ay1, ax0, ax1 = _mask_bbox(atlas_img > 1.0)
    ty0, ty1, tx0, tx1 = _mask_bbox(target_mask)

    th = max(ty1 - ty0, 10.0)
    tw = max(tx1 - tx0, 10.0)
    ah = max(ay1 - ay0, 10.0)
    aw = max(ax1 - ax0, 10.0)

    grid_y, grid_x = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    src_y = (grid_y - ty0) * (ah / th) + ay0
    src_x = (grid_x - tx0) * (aw / tw) + ax0
    coords = np.array([src_y, src_x])

    warped_img = ndimage.map_coordinates(atlas_img, coords, order=1, mode="constant", cval=0.0)
    warped_lbl = ndimage.map_coordinates(atlas_lbl, coords, order=0, mode="constant", cval=0)
    return warped_img.astype(np.float32), warped_lbl.astype(np.uint8)


def _slice_similarity(patient_img: np.ndarray, patient_mask: np.ndarray, atlas_img: np.ndarray, atlas_lbl: np.ndarray) -> float:
    warped_atlas, _ = affine_fit_atlas_to_slice(atlas_img, atlas_lbl, patient_mask)
    atlas_mask = warped_atlas > 1.0
    inter = np.count_nonzero(patient_mask & atlas_mask)
    denom_dice = np.count_nonzero(patient_mask) + np.count_nonzero(atlas_mask) + 1e-6
    dice = 2.0 * inter / denom_dice

    # Normalisasi z-score di dalam irisan otak untuk korelasi struktur internal
    union = patient_mask & atlas_mask
    if np.count_nonzero(union) < 2000:
        return -1.0

    p_vals = patient_img[union]
    a_vals = warped_atlas[union]
    p_norm = (p_vals - p_vals.mean()) / (p_vals.std() + 1e-5)
    a_norm = (a_vals - a_vals.mean()) / (a_vals.std() + 1e-5)
    ncc = float(np.mean(p_norm * a_norm))

    # Kecocokan struktur gelap CSF/ventrikel di bagian dalam otak
    inner = ndimage.distance_transform_edt(union) > 14.0
    if np.count_nonzero(inner) > 500:
        p_csf = (patient_img[inner] < np.percentile(p_vals, 20)).astype(np.float32)
        a_csf = (warped_atlas[inner] < np.percentile(a_vals, 20)).astype(np.float32)
        csf_corr = float(
            np.sum((p_csf - p_csf.mean()) * (a_csf - a_csf.mean()))
            / (np.linalg.norm(p_csf - p_csf.mean()) * np.linalg.norm(a_csf - a_csf.mean()) + 1e-6)
        )
    else:
        csf_corr = 0.0

    # Penalti asimetri bentuk kiri-kanan bagian frontal atas (menghindari atap orbita/sphenoid di bawah BGL)
    H, W = patient_mask.shape
    ant_mask = patient_mask[: H // 2, :]
    left_ant = np.count_nonzero(ant_mask[:, : W // 2])
    right_ant = np.count_nonzero(ant_mask[:, W // 2 :])
    ant_sym = 1.0 - abs(left_ant - right_ant) / (left_ant + right_ant + 1.0)

    return 0.35 * dice + 0.30 * ncc + 0.20 * csf_corr + 0.15 * ant_sym


def select_bgl_sgl_slices(
    study_data: dict,
    bgl_atlas: tuple[np.ndarray, np.ndarray],
    sgl_atlas: tuple[np.ndarray, np.ndarray],
) -> tuple[int, int]:
    """
    Memilih indeks slice BGL dan SGL terbaik dari volume pasien secara otomatis.
    """
    brain_slices = study_data["brain_slices"]
    brain_masks = study_data["brain_masks"]
    locs = np.array(study_data["slice_locations"], dtype=np.float64)

    areas = brain_masks.sum(axis=(1, 2))
    max_area = float(np.max(areas)) if len(areas) > 0 else 0.0
    valid = np.where(areas >= 0.45 * max_area)[0]
    if len(valid) < 4:
        mid = len(brain_slices) // 2
        return max(0, mid - 2), min(len(brain_slices) - 1, mid + 2)

    n_val = len(valid)
    # Zona anatomi BGL: 34% s/d 62% dari tumpukan intrakranial (di atas atap orbita)
    bgl_candidates = valid[int(0.34 * n_val) : max(int(0.34 * n_val) + 1, int(0.62 * n_val))]
    best_bgl = int(bgl_candidates[0])
    best_bgl_score = -1e9
    for idx in bgl_candidates:
        sc = _slice_similarity(brain_slices[idx], brain_masks[idx], bgl_atlas[0], bgl_atlas[1])
        if sc > best_bgl_score:
            best_bgl_score = sc
            best_bgl = int(idx)

    # Zona anatomi SGL: berada di atas BGL (~12 s/d 32 mm lebih kranial, atau minimal +2 slice)
    dz = np.median(np.abs(np.diff(locs))) if len(locs) > 1 else 2.5
    if dz > 0.2:
        min_step = max(2, int(round(12.0 / dz)))
        max_step = max(min_step + 2, int(round(32.0 / dz)))
        sgl_candidates = [i for i in valid if (best_bgl + min_step) <= i <= (best_bgl + max_step)]
    else:
        sgl_candidates = []

    if not sgl_candidates:
        bgl_pos = int(np.searchsorted(valid, best_bgl))
        sgl_start = min(n_val - 1, bgl_pos + max(2, int(0.14 * n_val)))
        sgl_end = min(n_val, max(sgl_start + 1, int(0.85 * n_val)))
        sgl_candidates = valid[sgl_start:sgl_end].tolist()

    best_sgl = int(sgl_candidates[0])
    best_sgl_score = -1e9
    for idx in sgl_candidates:
        sc = _slice_similarity(brain_slices[idx], brain_masks[idx], sgl_atlas[0], sgl_atlas[1])
        if sc > best_sgl_score:
            best_sgl_score = sc
            best_sgl = int(idx)

    return best_bgl, best_sgl


def register_atlas_to_slice(
    atlas_img: np.ndarray,
    atlas_lbl: np.ndarray,
    patient_img: np.ndarray,
    patient_mask: np.ndarray,
    n_iters: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Registrasi 2 tahap (Affine Bounding-Box + Smooth Thirion Demons) dari Atlas ke slice pasien.
    Mengembalikan:
        reg_atlas_img : citra atlas yang sudah ter-warp ke geometri otak pasien
        reg_atlas_lbl : peta label regio ASPECTS (uint8) pada geometri otak pasien
    """
    aff_img, aff_lbl = affine_fit_atlas_to_slice(atlas_img, atlas_lbl, patient_mask)
    H, W = patient_img.shape

    # Signed Distance Map terklip agar kontur luar otak Atlas menyatu mulus ke kontur otak pasien
    def _signed_dist(m: np.ndarray) -> np.ndarray:
        sd = ndimage.distance_transform_edt(m) - ndimage.distance_transform_edt(~m)
        return np.clip(sd, -25.0, 25.0).astype(np.float32) / 25.0

    fixed_sd = _signed_dist(patient_mask)
    fixed_int = ndimage.gaussian_filter(patient_img, sigma=2.0)
    f_max = np.percentile(fixed_int[patient_mask], 95) if np.any(patient_mask) else 60.0
    fixed_norm = np.clip(fixed_int / max(float(f_max), 10.0), 0.0, 1.2)

    mov_base_int = ndimage.gaussian_filter(aff_img, sigma=2.0)
    aff_mask = aff_img > 1.0
    m_max = np.percentile(mov_base_int[aff_mask], 95) if np.any(aff_mask) else 55.0
    mov_base_norm = np.clip(mov_base_int / max(float(m_max), 10.0), 0.0, 1.2)
    mov_base_sd = _signed_dist(aff_mask)

    gy_f, gx_f = np.gradient(fixed_sd)
    iy_f, ix_f = np.gradient(fixed_norm)

    grid_y, grid_x = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    disp_y = np.zeros((H, W), dtype=np.float32)
    disp_x = np.zeros((H, W), dtype=np.float32)

    for it in range(n_iters):
        coords = np.array([grid_y + disp_y, grid_x + disp_x])
        cur_sd = ndimage.map_coordinates(mov_base_sd, coords, order=1, mode="constant", cval=-1.0)
        cur_int = ndimage.map_coordinates(mov_base_norm, coords, order=1, mode="constant", cval=0.0)

        # Gaya kontur bentuk otak (Signed Distance)
        diff_sd = cur_sd - fixed_sd
        denom_sd = gx_f * gx_f + gy_f * gy_f + diff_sd * diff_sd + 0.02
        uy_sd = -diff_sd * gy_f / denom_sd
        ux_sd = -diff_sd * gx_f / denom_sd

        # Gaya struktur internal (ventrikel / fisura Sylvii)
        diff_int = cur_int - fixed_int * 0.0 + (cur_int - fixed_norm)
        denom_int = ix_f * ix_f + iy_f * iy_f + diff_int * diff_int + 0.04
        uy_int = -diff_int * iy_f / denom_int
        ux_int = -diff_int * ix_f / denom_int

        step_y = np.clip(1.6 * uy_sd + 0.6 * uy_int, -3.0, 3.0)
        step_x = np.clip(1.6 * ux_sd + 0.6 * ux_int, -3.0, 3.0)

        sigma = 12.0 if it < n_iters // 2 else 8.5
        disp_y = ndimage.gaussian_filter(disp_y + step_y, sigma=sigma)
        disp_x = ndimage.gaussian_filter(disp_x + step_x, sigma=sigma)

    final_coords = np.array([grid_y + disp_y, grid_x + disp_x])
    reg_img = ndimage.map_coordinates(aff_img, final_coords, order=1, mode="constant", cval=0.0)
    reg_lbl = ndimage.map_coordinates(aff_lbl, final_coords, order=0, mode="constant", cval=0)
    reg_lbl = np.where(patient_mask, reg_lbl, 0).astype(np.uint8)
    return reg_img.astype(np.float32), reg_lbl


def colorize_aspects_labels(lbl: np.ndarray) -> np.ndarray:
    """Mengubah mask integer (0..10) menjadi citra RGB berwarna sesuai palet ASPECTS-281."""
    rgb = np.zeros((*lbl.shape, 3), dtype=np.float32)
    for region_id, color in ASPECTS_COLORS.items():
        m = lbl == region_id
        if np.any(m):
            rgb[m] = color
    return rgb


def render_3panel_aspects(
    brain_img: np.ndarray,
    reg_lbl: np.ndarray,
    title_prefix: str,
    save_path: Path | None = None,
    lesion_mask: np.ndarray | None = None,
    alpha: float = 0.62,
):
    """
    Membuat visualisasi 3 panel persis seperti gambar referensi pengguna:
    [1] Skull-Stripped Brain  |  [2] Segmentation Labels  |  [3] Brain + Segmentation
    """
    norm_gray = np.clip(brain_img / 65.0, 0.0, 1.0)
    gray_rgb = np.stack([norm_gray, norm_gray, norm_gray], axis=-1)
    lbl_rgb = colorize_aspects_labels(reg_lbl)

    overlay = gray_rgb.copy()
    fg = reg_lbl > 0
    overlay[fg] = (1.0 - alpha) * gray_rgb[fg] + alpha * lbl_rgb[fg]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), facecolor="white")
    axes[0].imshow(norm_gray, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"{title_prefix}", fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(lbl_rgb)
    axes[1].set_title("Segmentation Labels", fontsize=12)
    axes[1].axis("off")

    axes[2].imshow(overlay)
    if lesion_mask is not None and np.any(lesion_mask > 0):
        # Kontur putih tipis untuk area core/lesi CTP (opsional untuk verifikasi klinis)
        if np.any(lesion_mask == 1):
            axes[2].contour(lesion_mask == 1, levels=[0.5], colors=["#00ffff"], linewidths=1.3)
    axes[2].set_title("Patient Brain + ASPECTS Segmentation", fontsize=12)
    axes[2].axis("off")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig
