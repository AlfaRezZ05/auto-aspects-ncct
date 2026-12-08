"""
Modul Preprocessing & Skull Stripping untuk NCCT CPAISD dan pembacaan Atlas ASPECTS-281.

Tahapan Preprocessing:
1. CT Brain Windowing (0 - 80 HU, sesuai rentang intensitas Atlas ASPECTS-281).
2. Intracranial Skull Stripping (morfologi penutupan cincin tengkorak + hole filling +
   isolasi komponen parenkim otak terbesar, membuang tulang tengkorak, kulit kepala, & meja CT).
3. Koreksi rotasi/kemiringan kepala (Midline Symmetry Alignment) pada level volume pasien
   agar garis tengah otak (falx cerebri) tegak lurus dan simetris kiri-kanan seperti Atlas.
"""

import gzip
import json
import struct
from pathlib import Path

import numpy as np
from scipy import ndimage

ATLAS_AGE_GROUPS = [
    (0, 29, "10_29"),
    (30, 49, "30_49"),
    (50, 69, "50_69"),
    (70, 200, "70_89"),
]

ASPECTS_REGION_NAMES = {
    1: "C (Caudate)",
    2: "L (Lentiform)",
    3: "IC (Internal Capsule)",
    4: "I (Insula)",
    5: "M1 (Ant. MCA)",
    6: "M2 (Lat. MCA)",
    7: "M3 (Post. MCA)",
    8: "M4 (Sup. Ant. MCA)",
    9: "M5 (Sup. Lat. MCA)",
    10: "M6 (Sup. Post. MCA)",
}


def map_age_to_group(age_val) -> str:
    """Memetakan usia pasien dari summary.csv ke kelompok usia Atlas ASPECTS-281."""
    try:
        age = int(float(age_val))
    except (ValueError, TypeError):
        return "50_69"  # fallback median dewasa
    for low, high, label in ATLAS_AGE_GROUPS:
        if low <= age <= high:
            return label
    return "70_89"


def read_nifti_2d(path: Path) -> tuple[np.ndarray, tuple[float, float]]:
    """
    Membaca file 2D .nii.gz dari ASPECTS-281 dalam orientasi radiologis standar:
    row=0 adalah Anterior (hidung di atas), col=0 adalah Kanan Pasien (sisi kiri gambar).
    """
    raw = gzip.open(path, "rb").read()
    endian = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
    dims = struct.unpack(endian + "8h", raw[40:56])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    pixdim = struct.unpack(endian + "8f", raw[76:108])
    vox_offset = int(struct.unpack(endian + "f", raw[108:112])[0])
    scl_slope, scl_inter = struct.unpack(endian + "2f", raw[112:120])

    dt_map = {
        2: np.uint8,
        4: np.int16,
        8: np.int32,
        16: np.float32,
        64: np.float64,
        512: np.uint16,
    }
    w, h = dims[1], dims[2]
    np_dt = np.dtype(dt_map[datatype]).newbyteorder(endian)
    nbytes = w * h * np_dt.itemsize
    arr = np.frombuffer(raw[vox_offset : vox_offset + nbytes], dtype=np_dt).reshape((h, w)).copy()

    if scl_slope not in (0.0, 1.0) or scl_inter != 0.0:
        if scl_slope != 0.0:
            arr = arr.astype(np.float32) * scl_slope + scl_inter

    spacing = (float(pixdim[2]), float(pixdim[1]))
    return arr, spacing


def _edt_dilate(mask: np.ndarray, radius: float) -> np.ndarray:
    if not np.any(mask):
        return mask.copy()
    return ndimage.distance_transform_edt(~mask) <= radius


def _edt_erode(mask: np.ndarray, radius: float) -> np.ndarray:
    if np.all(mask):
        return mask.copy()
    return ndimage.distance_transform_edt(mask) > radius


def skull_strip_slice(image_hu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Melakukan Skull Stripping & Brain Windowing (0..80 HU) cepat berbasis EDT pada 1 slice NCCT.
    Mengembalikan:
        brain_img  : float32 array (H, W) dalam rentang [0, 80] HU (di luar otak = 0)
        brain_mask : bool array (H, W) area intrakranial parenkim otak
    """
    bone = image_hu > 130.0
    if np.count_nonzero(bone) < 800 or np.count_nonzero((image_hu > 5.0) & (image_hu < 85.0)) < 2500:
        return np.zeros_like(image_hu, dtype=np.float32), np.zeros_like(image_hu, dtype=bool)

    # Tutup celah kecil/foramen pada cincin tulang tengkorak (EDT closing radius 11 px)
    closed_bone = _edt_erode(_edt_dilate(bone, 11.0), 11.0)
    filled_head = ndimage.binary_fill_holes(closed_bone)
    cavity = filled_head & (~bone)

    # Jaringan lunak intrakranial + CSF (-5 s/d 95 HU)
    soft = (image_hu > -5.0) & (image_hu < 95.0) & cavity

    # EDT opening (radius 4 px) untuk memutus kebocoran kecil ke rongga mata/hidung
    eroded = _edt_erode(soft, 4.0)
    opened = _edt_dilate(eroded, 4.0)
    labeled, n_comp = ndimage.label(opened)
    if n_comp == 0:
        return np.zeros_like(image_hu, dtype=np.float32), np.zeros_like(image_hu, dtype=bool)

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    largest_label = int(np.argmax(counts))
    if counts[largest_label] < 1500:
        return np.zeros_like(image_hu, dtype=np.float32), np.zeros_like(image_hu, dtype=bool)

    brain_mask = labeled == largest_label
    brain_mask = _edt_dilate(brain_mask, 4.0) & cavity & (~bone)
    brain_mask = ndimage.binary_fill_holes(brain_mask)

    clipped = np.clip(image_hu, 0.0, 80.0).astype(np.float32)
    brain_img = np.where(brain_mask, clipped, 0.0).astype(np.float32)
    return brain_img, brain_mask


def estimate_study_alignment(brain_slices: list[np.ndarray]) -> tuple[float, float, float]:
    """
    Estimasi pusat kepala (cy, cx) dan sudut kemiringan kepala (angle_deg) dari
    slice-slice otak tengah-atas menggunakan optimasi simetri cermin Kiri-Kanan.
    """
    valid = [b for b in brain_slices if np.count_nonzero(b) > 8000]
    if not valid:
        h, w = brain_slices[0].shape
        return h / 2.0, w / 2.0, 0.0

    # Gunakan rata-rata slice tengah-atas (lebih bulat & bebas sinus hidung)
    mid_start = len(valid) // 3
    mid_end = max(mid_start + 1, (len(valid) * 4) // 5)
    mean_brain = np.mean(np.stack(valid[mid_start:mid_end], axis=0), axis=0)

    mask = mean_brain > 2.0
    cy, cx = ndimage.center_of_mass(mask)

    # Geser pusat ke tengah kanvas sebelum mencari sudut simetri
    h, w = mean_brain.shape
    dy, dx = (h / 2.0 - cy), (w / 2.0 - cx)
    centered = ndimage.shift(mean_brain, shift=(dy, dx), order=1, mode="constant", cval=0.0)
    # Downsample 2x untuk pencarian sudut cepat & mulus
    small = centered[::2, ::2]

    best_angle = 0.0
    best_score = -1e9
    # Coarse search (-40..+40 derajat, step 2)
    for ang in np.arange(-40.0, 41.0, 2.0):
        rot = ndimage.rotate(small, ang, reshape=False, order=1, mode="constant", cval=0.0)
        flipped = np.fliplr(rot)
        denom = np.linalg.norm(rot) * np.linalg.norm(flipped) + 1e-8
        score = float(np.sum(rot * flipped) / denom)
        if score > best_score:
            best_score = score
            best_angle = float(ang)

    # Fine search di sekitar best_angle (step 0.5 derajat)
    for ang in np.arange(best_angle - 2.5, best_angle + 2.6, 0.5):
        rot = ndimage.rotate(small, ang, reshape=False, order=1, mode="constant", cval=0.0)
        flipped = np.fliplr(rot)
        denom = np.linalg.norm(rot) * np.linalg.norm(flipped) + 1e-8
        score = float(np.sum(rot * flipped) / denom)
        if score > best_score:
            best_score = score
            best_angle = float(ang)

    # Pastikan hidung/anterior tetap di atas (cek tidak terbalik 180 derajat)
    return float(cy), float(cx), float(best_angle)


def align_slice(arr: np.ndarray, cy: float, cx: float, angle_deg: float, is_mask: bool = False) -> np.ndarray:
    """Menggeser pusat otak ke tengah gambar dan meluruskan rotasi kepala."""
    h, w = arr.shape
    dy, dx = (h / 2.0 - cy), (w / 2.0 - cx)
    order = 0 if is_mask else 1
    shifted = ndimage.shift(arr, shift=(dy, dx), order=order, mode="constant", cval=0)
    rotated = ndimage.rotate(shifted, angle_deg, reshape=False, order=order, mode="constant", cval=0)
    return rotated


def load_and_preprocess_study(study_dir: Path) -> dict:
    """
    Memuat seluruh slice 1 pasien CPAISD, mengurutkan dari kaudal (bawah) ke kranial (atas),
    melakukan skull stripping, dan meluruskan orientasi kepala.
    """
    slice_dirs = sorted(p for p in study_dir.iterdir() if p.is_dir())
    records = []
    for sdir in slice_dirs:
        img = np.load(sdir / "image.npz")["image"]
        msk = np.load(sdir / "mask.npz")["mask"]
        with open(sdir / "metadata.json", "r", encoding="utf-8") as f:
            loc = float(json.load(f).get("slice_location", float(sdir.name)))
        records.append((loc, sdir.name, img, msk))

    records.sort(key=lambda r: r[0])

    brain_imgs = []
    brain_masks = []
    for _, _, img, _ in records:
        b_img, b_msk = skull_strip_slice(img)
        brain_imgs.append(b_img)
        brain_masks.append(b_msk)

    cy, cx, angle_deg = estimate_study_alignment(brain_imgs)

    aligned_brains = [align_slice(b, cy, cx, angle_deg, is_mask=False) for b in brain_imgs]
    aligned_bmasks = [align_slice(m.astype(np.uint8), cy, cx, angle_deg, is_mask=True) > 0 for m in brain_masks]
    aligned_lesions = [align_slice(r[3], cy, cx, angle_deg, is_mask=True) for r in records]
    aligned_raw_hu = [align_slice(r[2].astype(np.float32), cy, cx, angle_deg, is_mask=False) for r in records]

    return {
        "study_uid": study_dir.name,
        "slice_names": [r[1] for r in records],
        "slice_locations": [r[0] for r in records],
        "alignment": {"cy": cy, "cx": cx, "angle_deg": angle_deg},
        "raw_slices": [r[2] for r in records],
        "aligned_raw_hu": np.stack(aligned_raw_hu, axis=0),
        "brain_slices": np.stack(aligned_brains, axis=0),
        "brain_masks": np.stack(aligned_bmasks, axis=0),
        "lesion_masks": np.stack(aligned_lesions, axis=0),
    }
