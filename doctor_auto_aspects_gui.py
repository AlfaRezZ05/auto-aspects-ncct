"""
Auto-ASPECTS Clinical GUI untuk Dokter (Input DICOM Langsung)
Aplikasi desktop ramah pengguna untuk dokter radiologi/neurologi:
1. Input 1 Folder Studi DICOM (flat *.dcm maupun nested subfolder seperti CPAISD)
   ATAU 1 File DICOM tunggal (.dcm).
2. Otomatis membaca Hounsfield Units (RescaleSlope/Intercept), melakukan Skull Stripping,
   meluruskan kemiringan kepala, memilih slice BGL & SGL, dan memetakan 10 regio ASPECTS
   sesuai kelompok usia pasien (Atlas ASPECTS-281).
3. Menjalankan inferensi AI (Radiomics Asimetri ML dan/atau 2D U-Net jika tersedia)
   untuk menghitung skor Auto-ASPECTS objektif (0-10) per hemisfer & rincian 10 regio.
4. Dilengkapi indikator triage klinis (ASPECTS >= 6 vs < 6) dan ekspor laporan PNG.

Jalankan:
    python3 doctor_auto_aspects_gui.py
"""

from pathlib import Path
import pickle
import struct
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np
import pandas as pd
from scipy import ndimage, stats

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from aspects_preprocessing import (
    ASPECTS_REGION_NAMES,
    align_slice,
    estimate_study_alignment,
    map_age_to_group,
    skull_strip_slice,
)
from aspects_registration import (
    AspectsAtlasBank,
    colorize_aspects_labels,
    register_atlas_to_slice,
    select_bgl_sgl_slices,
)

PROJECT_DIR = Path(__file__).resolve().parent
ATLAS_DIR = PROJECT_DIR / "labelled" / "ASPECTS-281"
MODEL_DIR = PROJECT_DIR / "processed_aspects" / "models"


# =============================================================================
# 1. DICOM READER (pydicom -> fallback pure-Python uncompressed DICOM reader)
# =============================================================================
def _read_dicom_fallback(dcm_path: Path) -> tuple[np.ndarray, dict]:
    """
    Fallback ringan pembaca DICOM uncompressed (Explicit/Implicit VR Little Endian)
    jika pydicom belum terpasang di environment.
    """
    data = dcm_path.read_bytes()
    meta: dict = {"slice_location": None, "age": None, "sex": "unknown", "manufacturer": "unknown"}

    # Cari tag PixelData (7FE0, 0010)
    idx = 132 if data[128:132] == b"DICM" else 0
    rows = cols = 512
    bits_alloc = 16
    pixel_rep = 1
    slope = 1.0
    intercept = 0.0
    pixel_bytes = None

    explicit_vr_set = {
        b"AE", b"AS", b"AT", b"CS", b"DA", b"DS", b"DT", b"FL", b"FD", b"IS",
        b"LO", b"LT", b"OB", b"OD", b"OF", b"OW", b"PN", b"SH", b"SL", b"SQ",
        b"SS", b"ST", b"TM", b"UI", b"UL", b"UN", b"US", b"UT",
    }
    long_vrs = {b"OB", b"OD", b"OF", b"OW", b"SQ", b"UN", b"UT"}

    n = len(data)
    while idx + 8 <= n:
        grp, elem = struct.unpack_from("<HH", data, idx)
        idx += 4
        vr = data[idx : idx + 2]
        if vr in explicit_vr_set:
            idx += 2
            if vr in long_vrs:
                idx += 2
                length = struct.unpack_from("<I", data, idx)[0]
                idx += 4
            else:
                length = struct.unpack_from("<H", data, idx)[0]
                idx += 2
        else:
            length = struct.unpack_from("<I", data, idx)[0]
            idx += 4

        if length == 0xFFFFFFFF:
            # Undefined length sequence/encapsulated -> skip safely
            break

        val = data[idx : idx + length]
        idx += length

        if (grp, elem) == (0x0028, 0x0010) and len(val) >= 2:
            rows = struct.unpack_from("<H", val, 0)[0]
        elif (grp, elem) == (0x0028, 0x0011) and len(val) >= 2:
            cols = struct.unpack_from("<H", val, 0)[0]
        elif (grp, elem) == (0x0028, 0x0100) and len(val) >= 2:
            bits_alloc = struct.unpack_from("<H", val, 0)[0]
        elif (grp, elem) == (0x0028, 0x0103) and len(val) >= 2:
            pixel_rep = struct.unpack_from("<H", val, 0)[0]
        elif (grp, elem) == (0x0028, 0x1052):
            try:
                intercept = float(val.decode("ascii", errors="ignore").strip().split("\\")[0])
            except ValueError:
                pass
        elif (grp, elem) == (0x0028, 0x1053):
            try:
                slope = float(val.decode("ascii", errors="ignore").strip().split("\\")[0])
            except ValueError:
                pass
        elif (grp, elem) == (0x0020, 0x1041):
            try:
                meta["slice_location"] = float(val.decode("ascii", errors="ignore").strip())
            except ValueError:
                pass
        elif (grp, elem) == (0x0020, 0x0032) and meta["slice_location"] is None:
            try:
                parts = val.decode("ascii", errors="ignore").strip().split("\\")
                if len(parts) == 3:
                    meta["slice_location"] = float(parts[2])
            except ValueError:
                pass
        elif (grp, elem) == (0x0010, 0x1010):
            s = val.decode("ascii", errors="ignore").strip()
            digits = "".join(ch for ch in s if ch.isdigit())
            if digits:
                meta["age"] = int(digits)
        elif (grp, elem) == (0x0010, 0x0040):
            s = val.decode("ascii", errors="ignore").strip()
            if s:
                meta["sex"] = s
        elif (grp, elem) == (0x0008, 0x0070):
            s = val.decode("ascii", errors="ignore").strip()
            if s:
                meta["manufacturer"] = s
        elif (grp, elem) == (0x7FE0, 0x0010):
            pixel_bytes = val
            break

    if pixel_bytes is None:
        raise RuntimeError(
            f"Tidak dapat membaca PixelData dari {dcm_path.name}. "
            "Jika DICOM terkompresi (JPEG/RLE), install pydicom: pip install pydicom"
        )

    dt = np.int16 if (bits_alloc == 16 and pixel_rep == 1) else np.uint16
    arr = np.frombuffer(pixel_bytes[: rows * cols * 2], dtype=dt).reshape((rows, cols)).astype(np.float32)
    hu = arr * slope + intercept
    return hu, meta


def read_dicom_slice(dcm_path: Path) -> tuple[np.ndarray, dict]:
    """Membaca 1 file DICOM (.dcm) menjadi citra Hounsfield Unit (HU) dan metadata."""
    try:
        import pydicom  # type: ignore

        ds = pydicom.dcmread(str(dcm_path))
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        hu = arr * slope + intercept

        loc = getattr(ds, "SliceLocation", None)
        if loc is None and hasattr(ds, "ImagePositionPatient"):
            loc = float(ds.ImagePositionPatient[2])
        elif loc is not None:
            loc = float(loc)

        age_raw = str(getattr(ds, "PatientAge", ""))
        digits = "".join(ch for ch in age_raw if ch.isdigit())
        age_val = int(digits) if digits else None

        meta = {
            "slice_location": loc,
            "age": age_val,
            "sex": str(getattr(ds, "PatientSex", "unknown")) or "unknown",
            "manufacturer": str(getattr(ds, "Manufacturer", "unknown")) or "unknown",
        }
        return hu, meta
    except ImportError:
        return _read_dicom_fallback(dcm_path)


# =============================================================================
# 2. EKSTRAKSI FITUR RADIOMICS & INFERENSI AI (RADIOMICS ML + 2D U-NET)
# =============================================================================
def _texture_maps(brain_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = np.gradient(brain_img)
    grad_mag = np.hypot(gx, gy).astype(np.float32)
    mu = ndimage.uniform_filter(brain_img, size=5)
    mu2 = ndimage.uniform_filter(brain_img * brain_img, size=5)
    local_std = np.sqrt(np.maximum(mu2 - mu * mu, 0.0)).astype(np.float32)
    return grad_mag, local_std


def _roi_stats(brain_center, brain_slab, grad_mag, local_std, roi_mask) -> dict[str, float]:
    vals = brain_center[roi_mask]
    paren = vals[vals > 3.0]
    if len(paren) < 15:
        paren = vals if len(vals) > 0 else np.zeros(5, dtype=np.float32)

    p10, p25, p50, p75, p90 = np.percentile(paren, [10, 25, 50, 75, 90])
    mean_hu = float(np.mean(paren))
    std_hu = float(np.std(paren))
    skew_hu = float(stats.skew(paren)) if len(paren) > 8 and std_hu > 1e-4 else 0.0
    kurt_hu = float(stats.kurtosis(paren)) if len(paren) > 8 and std_hu > 1e-4 else 0.0

    slab_vals = brain_slab[:, roi_mask]
    slab_paren = slab_vals[slab_vals > 3.0]
    slab_mean = float(np.mean(slab_paren)) if len(slab_paren) > 0 else mean_hu
    slab_p25 = float(np.percentile(slab_paren, 25)) if len(slab_paren) > 0 else float(p25)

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
        "hypo_22": float(np.mean(paren < 22.0)),
        "hypo_26": float(np.mean(paren < 26.0)),
        "hypo_30": float(np.mean(paren < 30.0)),
        "hypo_34": float(np.mean(paren < 34.0)),
        "slab_hu_mean": slab_mean,
        "slab_hu_p25": slab_p25,
        "grad_mean": float(np.mean(grad_mag[roi_mask])) if np.any(roi_mask) else 0.0,
        "local_std_mean": float(np.mean(local_std[roi_mask])) if np.any(roi_mask) else 0.0,
        "roi_pixels": int(np.count_nonzero(roi_mask)),
    }


def extract_patient_radiomics_df(
    bgl_slab: np.ndarray | None,
    bgl_lbl: np.ndarray | None,
    sgl_slab: np.ndarray | None,
    sgl_lbl: np.ndarray | None,
    age_val: float,
    sex_val: str = "unknown",
) -> pd.DataFrame:
    """Membangun DataFrame fitur 20 ROI (10 Kanan + 10 Kiri) siap pakai untuk model Radiomics ML."""
    age_grp = map_age_to_group(age_val)
    ref = bgl_lbl if bgl_lbl is not None else sgl_lbl
    assert ref is not None
    H, W = ref.shape
    mid_x = W // 2
    hemis = {"R": np.arange(W)[None, :] < mid_x, "L": np.arange(W)[None, :] >= mid_x}

    bgl_g = _texture_maps(bgl_slab[1]) if bgl_slab is not None else (None, None)
    sgl_g = _texture_maps(sgl_slab[1]) if sgl_slab is not None else (None, None)

    raw_stats: dict[tuple[str, int], dict] = {}
    active_regs = []
    if bgl_lbl is not None and bgl_slab is not None:
        active_regs.extend(range(1, 8))
    if sgl_lbl is not None and sgl_slab is not None:
        active_regs.extend(range(8, 11))

    for reg_id in active_regs:
        is_bgl = reg_id <= 7
        lbl_map = bgl_lbl if is_bgl else sgl_lbl
        slab = bgl_slab if is_bgl else sgl_slab
        g_map, ls_map = bgl_g if is_bgl else sgl_g
        for hemi, h_mask in hemis.items():
            roi = (lbl_map == reg_id) & h_mask
            st = _roi_stats(slab[1], slab, g_map, ls_map, roi)
            st["level"] = "BGL" if is_bgl else "SGL"
            raw_stats[(hemi, reg_id)] = st

    hemi_mean_hu = {
        h: float(np.mean([raw_stats[(h, r)]["slab_hu_mean"] for r in active_regs]))
        for h in ("R", "L")
    }

    rows = []
    for reg_id in active_regs:
        for hemi in ("R", "L"):
            contra = "L" if hemi == "R" else "R"
            ipsi = raw_stats[(hemi, reg_id)]
            con = raw_stats[(contra, reg_id)]
            rows.append(
                {
                    "study_uid": "live_patient",
                    "age_num": float(age_val),
                    "age_missing": 0,
                    "age_group": age_grp,
                    "sex_clean": sex_val,
                    "hemisphere": hemi,
                    "level": ipsi["level"],
                    "region_id": reg_id,
                    "region_name": ASPECTS_REGION_NAMES[reg_id],
                    "roi_pixels": ipsi["roi_pixels"],
                    "hu_mean": ipsi["hu_mean"],
                    "hu_std": ipsi["hu_std"],
                    "hu_p10": ipsi["hu_p10"],
                    "hu_p25": ipsi["hu_p25"],
                    "hu_median": ipsi["hu_median"],
                    "hu_p75": ipsi["hu_p75"],
                    "hu_p90": ipsi["hu_p90"],
                    "hu_iqr": ipsi["hu_iqr"],
                    "hu_skew": ipsi["hu_skew"],
                    "hu_kurt": ipsi["hu_kurt"],
                    "hypo_22": ipsi["hypo_22"],
                    "hypo_26": ipsi["hypo_26"],
                    "hypo_30": ipsi["hypo_30"],
                    "hypo_34": ipsi["hypo_34"],
                    "slab_hu_mean": ipsi["slab_hu_mean"],
                    "slab_hu_p25": ipsi["slab_hu_p25"],
                    "grad_mean": ipsi["grad_mean"],
                    "local_std_mean": ipsi["local_std_mean"],
                    "asym_hu_diff": ipsi["hu_mean"] - con["hu_mean"],
                    "asym_hu_ratio": ipsi["hu_mean"] / (con["hu_mean"] + 1e-4),
                    "asym_slab_hu_diff": ipsi["slab_hu_mean"] - con["slab_hu_mean"],
                    "asym_slab_p25_diff": ipsi["slab_hu_p25"] - con["slab_hu_p25"],
                    "asym_median_diff": ipsi["hu_median"] - con["hu_median"],
                    "asym_p25_diff": ipsi["hu_p25"] - con["hu_p25"],
                    "asym_p10_diff": ipsi["hu_p10"] - con["hu_p10"],
                    "asym_std_diff": ipsi["hu_std"] - con["hu_std"],
                    "asym_hypo26_diff": ipsi["hypo_26"] - con["hypo_26"],
                    "asym_hypo30_diff": ipsi["hypo_30"] - con["hypo_30"],
                    "asym_hypo34_diff": ipsi["hypo_34"] - con["hypo_34"],
                    "asym_grad_diff": ipsi["grad_mean"] - con["grad_mean"],
                    "asym_lstd_diff": ipsi["local_std_mean"] - con["local_std_mean"],
                    "hemi_global_hu_diff": hemi_mean_hu[hemi] - hemi_mean_hu[contra],
                }
            )

    df = pd.DataFrame(rows)
    df["asym_zscore"] = df["asym_slab_hu_diff"] / (df["hu_std"] + 1.0)
    h_mu = df.groupby("hemisphere")["slab_hu_mean"].transform("mean")
    h_sd = df.groupby("hemisphere")["slab_hu_mean"].transform("std").fillna(1.0)
    df["within_hemi_hu_diff"] = df["slab_hu_mean"] - h_mu
    df["within_hemi_hu_z"] = df["within_hemi_hu_diff"] / (h_sd + 0.5)
    df["level_hemi_asym_mean"] = df.groupby(["hemisphere", "level"])["asym_slab_hu_diff"].transform("mean")
    df["level_hemi_hypo30_mean"] = df.groupby(["hemisphere", "level"])["asym_hypo30_diff"].transform("mean")
    return df


def predict_unet_mask(slab_3ch: np.ndarray, ckpt_path: Path) -> np.ndarray | None:
    """Inferensi 2D U-Net (jika checkpoint .pt sudah dilatih oleh pengguna)."""
    if not ckpt_path.exists():
        return None
    try:
        import torch
        from train_unet_aspects import UNet2D, _ct_win, _resize_2d

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        img_size = int(ckpt.get("img_size", 256))
        model = UNet2D(in_ch=4, base=32).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        ch0 = _ct_win(slab_3ch[1], 80.0, 40.0)
        ch1 = _ct_win(slab_3ch[1], 40.0, 40.0)
        ch2 = _ct_win(slab_3ch[0], 80.0, 40.0)
        ch3 = _ct_win(slab_3ch[2], 80.0, 40.0)
        x = np.stack([_resize_2d(c, img_size, 1) for c in (ch0, ch1, ch2, ch3)], axis=0)[None, ...]
        with torch.no_grad():
            prob = torch.sigmoid(model(torch.from_numpy(x).to(device))).cpu().numpy()[0, 0]
        prob_full = _resize_2d(prob, slab_3ch.shape[1], order=1)
        return prob_full
    except Exception:
        return None


# =============================================================================
# 3. APLIKASI DESKTOP GUI UNTUK DOKTER
# =============================================================================
class DoctorAutoAspectsGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Auto-ASPECTS Clinical Assistant — DICOM Stroke Analyzer")
        self.geometry("1460x880")
        self.minsize(1160, 720)

        self.atlas = AspectsAtlasBank(ATLAS_DIR)
        self.radiomics_bundle = self._load_radiomics_model()
        self.unet_ckpt_path = MODEL_DIR / "unet_core_best.pt"

        # State hasil pasien aktif
        self.result: dict | None = None

        self.age_var = tk.StringVar(value="60")
        self.single_level_var = tk.StringVar(value="BGL")
        self.view_level_var = tk.StringVar(value="BGL")
        self.window_mode_var = tk.StringVar(value="Brain (W:80, L:40)")
        self.alpha_var = tk.DoubleVar(value=0.58)
        self.show_unet_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(
            value="Siap. Klik 'Buka Folder Studi DICOM' atau 'Buka 1 File DICOM' untuk memulai analisis."
        )

        self._build_ui()

    def _load_radiomics_model(self) -> dict | None:
        p = MODEL_DIR / "radiomics_core_best.pkl"
        if p.exists():
            with open(p, "rb") as f:
                return pickle.load(f)
        return None

    def _build_ui(self):
        # Header Bar
        header = tk.Frame(self, bg="#0f2942", height=54)
        header.pack(fill=tk.X)
        tk.Label(
            header,
            text="  Auto-ASPECTS Clinical Assistant",
            font=("Segoe UI", 15, "bold"),
            fg="white",
            bg="#0f2942",
        ).pack(side=tk.LEFT, pady=10)
        tk.Label(
            header,
            text="Objektif NCCT Stroke Analyzer  |  Atlas ASPECTS-281 + AI",
            font=("Segoe UI", 10),
            fg="#a8d1f0",
            bg="#0f2942",
        ).pack(side=tk.LEFT, padx=12)

        # Main split pane
        pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # === LEFT PANEL: INPUT & CONTROLS ===
        left = ttk.Frame(pane, width=360)
        pane.add(left, weight=0)

        in_box = ttk.LabelFrame(left, text="1. Input Citra DICOM Pasien", padding=8)
        in_box.pack(fill=tk.X, pady=(0, 8))

        age_row = ttk.Frame(in_box)
        age_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(age_row, text="Usia Pasien (tahun):").pack(side=tk.LEFT)
        ttk.Entry(age_row, textvariable=self.age_var, width=8).pack(side=tk.LEFT, padx=6)
        ttk.Label(age_row, text="(otomatis jika ada di DICOM)", foreground="#666").pack(side=tk.LEFT)

        ttk.Button(
            in_box,
            text="Buka Folder Studi DICOM (Full Volume BGL + SGL)",
            command=self.on_open_dicom_folder,
        ).pack(fill=tk.X, pady=(0, 5))

        single_row = ttk.Frame(in_box)
        single_row.pack(fill=tk.X)
        ttk.Button(
            single_row,
            text="Buka 1 File DICOM (.dcm)",
            command=self.on_open_single_dicom,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Combobox(
            single_row,
            textvariable=self.single_level_var,
            values=["BGL", "SGL"],
            width=6,
            state="readonly",
        ).pack(side=tk.LEFT, padx=(6, 0))

        self.progress = ttk.Progressbar(in_box, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=(8, 0))

        # Visual controls
        vis_box = ttk.LabelFrame(left, text="2. Tampilan & Window CT", padding=8)
        vis_box.pack(fill=tk.X, pady=(0, 8))

        lv_row = ttk.Frame(vis_box)
        lv_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(lv_row, text="Level Tampil:").pack(side=tk.LEFT)
        ttk.Radiobutton(
            lv_row, text="BGL (7 Regio)", value="BGL", variable=self.view_level_var, command=self.render_visuals
        ).pack(side=tk.LEFT, padx=6)
        ttk.Radiobutton(
            lv_row, text="SGL (3 Regio)", value="SGL", variable=self.view_level_var, command=self.render_visuals
        ).pack(side=tk.LEFT, padx=6)

        win_row = ttk.Frame(vis_box)
        win_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(win_row, text="CT Window:").pack(side=tk.LEFT)
        cb = ttk.Combobox(
            win_row,
            textvariable=self.window_mode_var,
            values=["Brain (W:80, L:40)", "Stroke (W:40, L:40)"],
            state="readonly",
        )
        cb.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 0))
        cb.bind("<<ComboboxSelected>>", lambda *_: self.render_visuals())

        al_row = ttk.Frame(vis_box)
        al_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(al_row, text="Opacity Overlay:").pack(side=tk.LEFT)
        ttk.Scale(
            al_row, from_=0.1, to=0.9, variable=self.alpha_var, command=lambda *_: self.render_visuals()
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 0))

        ttk.Checkbutton(
            vis_box,
            text="Tampilkan Kontur Prediksi 2D U-Net (Cyan)",
            variable=self.show_unet_var,
            command=self.render_visuals,
        ).pack(anchor=tk.W)

        ttk.Button(vis_box, text="Simpan Laporan Gambar (.png)", command=self.on_save_report_png).pack(
            fill=tk.X, pady=(6, 0)
        )

        # Score Card
        score_box = ttk.LabelFrame(left, text="3. Hasil Skor Auto-ASPECTS", padding=8)
        score_box.pack(fill=tk.X, pady=(0, 8))

        self.score_big_label = tk.Label(
            score_box,
            text="ASPECTS:  - / 10",
            font=("Segoe UI", 18, "bold"),
            fg="#0f2942",
        )
        self.score_big_label.pack(anchor=tk.W)

        self.hemi_score_label = tk.Label(
            score_box,
            text="Hemisfer Kanan: -/10   |   Hemisfer Kiri: -/10",
            font=("Segoe UI", 10),
            fg="#333",
        )
        self.hemi_score_label.pack(anchor=tk.W, pady=(2, 4))

        self.triage_badge = tk.Label(
            score_box,
            text="Menunggu input DICOM...",
            font=("Segoe UI", 9, "bold"),
            bg="#e9ecef",
            fg="#495057",
            padx=8,
            pady=5,
            wraplength=320,
            justify=tk.LEFT,
        )
        self.triage_badge.pack(fill=tk.X)

        # Model status
        rad_ok = "Aktif" if self.radiomics_bundle is not None else "Belum dilatih"
        unet_ok = "Aktif" if self.unet_ckpt_path.exists() else "Belum dilatih (opsional)"
        ttk.Label(
            score_box,
            text=f"AI Engine -> Radiomics: {rad_ok} | 2D U-Net: {unet_ok}",
            font=("Segoe UI", 8),
            foreground="#555",
        ).pack(anchor=tk.W, pady=(6, 0))

        # Region Table (Explainable AI)
        tbl_box = ttk.LabelFrame(left, text="4. Rincian 10 Regio (Explainable AI)", padding=4)
        tbl_box.pack(fill=tk.BOTH, expand=True)

        cols = ("reg", "hemi", "dhu", "prob", "status")
        self.tree = ttk.Treeview(tbl_box, columns=cols, show="headings", height=10)
        self.tree.heading("reg", text="Regio")
        self.tree.heading("hemi", text="Sisi")
        self.tree.heading("dhu", text="ΔHU")
        self.tree.heading("prob", text="AI %")
        self.tree.heading("status", text="Status")
        self.tree.column("reg", width=78)
        self.tree.column("hemi", width=42, anchor=tk.CENTER)
        self.tree.column("dhu", width=54, anchor=tk.E)
        self.tree.column("prob", width=52, anchor=tk.E)
        self.tree.column("status", width=86, anchor=tk.CENTER)
        vsb = ttk.Scrollbar(tbl_box, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        # === RIGHT PANEL: 3-PANEL CLINICAL VIEWER ===
        right = ttk.Frame(pane)
        pane.add(right, weight=1)

        self.fig = Figure(figsize=(11, 5.2), dpi=100, facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, right)
        toolbar.update()

        tk.Label(
            right,
            text="Catatan Medis: Aplikasi ini merupakan sistem pendukung keputusan klinis (CDSS). "
            "Diagnosis akhir dan keputusan terapi tetap menjadi tanggung jawab dokter.",
            font=("Segoe UI", 8, "italic"),
            fg="#666",
            anchor=tk.W,
        ).pack(fill=tk.X, pady=(2, 0))

        # Status bar
        ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W).pack(
            fill=tk.X, side=tk.BOTTOM
        )

    def _set_busy(self, busy: bool, msg: str):
        self.status_var.set(msg)
        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()

    def on_open_dicom_folder(self):
        folder = filedialog.askdirectory(
            title="Pilih Folder Studi DICOM Pasien (berisi file .dcm)",
            initialdir=str(PROJECT_DIR / "Dataset" / "dataset" / "test")
            if (PROJECT_DIR / "Dataset" / "dataset" / "test").exists()
            else str(PROJECT_DIR),
        )
        if not folder:
            return
        self._set_busy(True, f"Membaca dan menganalisis volume DICOM dari {Path(folder).name}...")
        threading.Thread(target=self._run_folder_pipeline, args=(Path(folder),), daemon=True).start()

    def on_open_single_dicom(self):
        fpath = filedialog.askopenfilename(
            title="Pilih 1 File DICOM (.dcm)",
            initialdir=str(PROJECT_DIR / "Dataset" / "dataset")
            if (PROJECT_DIR / "Dataset" / "dataset").exists()
            else str(PROJECT_DIR),
            filetypes=[("DICOM Files", "*.dcm *.DCM"), ("All Files", "*.*")],
        )
        if not fpath:
            return
        lv = self.single_level_var.get()
        self._set_busy(True, f"Menganalisis slice DICOM tunggal ({lv}): {Path(fpath).name}...")
        threading.Thread(target=self._run_single_pipeline, args=(Path(fpath), lv), daemon=True).start()

    def _score_radiomics(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if self.radiomics_bundle is not None:
            pipe = self.radiomics_bundle["pipeline"]
            cols = self.radiomics_bundle["features"]
            thr = float(self.radiomics_bundle["threshold"])
            probs = pipe.predict_proba(out[cols])[:, 1]
            out["ai_prob"] = probs
            out["ai_pred"] = (probs >= thr).astype(int)
        else:
            # Fallback klinis berbasis asimetri HU jika model .pkl belum dilatih
            probs = 1.0 / (1.0 + np.exp(out["asym_slab_hu_diff"].values + 2.5))
            out["ai_prob"] = probs
            out["ai_pred"] = (out["asym_slab_hu_diff"].values < -2.5).astype(int)
        return out

    def _run_folder_pipeline(self, folder: Path):
        try:
            dcm_files = sorted(folder.rglob("*.dcm")) + sorted(folder.rglob("*.DCM"))
            dcm_files = sorted(set(dcm_files))
            if not dcm_files:
                raise FileNotFoundError(f"Tidak ditemukan file .dcm di dalam folder {folder}")

            records = []
            detected_age = None
            detected_sex = "unknown"
            for i, f in enumerate(dcm_files):
                hu, meta = read_dicom_slice(f)
                if detected_age is None and meta.get("age") is not None:
                    detected_age = meta["age"]
                if detected_sex == "unknown" and meta.get("sex") not in (None, "unknown", ""):
                    detected_sex = meta["sex"]
                loc = meta["slice_location"] if meta["slice_location"] is not None else float(i)
                records.append((loc, f.name, hu))

            records.sort(key=lambda r: r[0])
            age_val = detected_age if detected_age is not None else float(self.age_var.get() or 60)

            brain_imgs, brain_masks = [], []
            for _, _, hu in records:
                b_img, b_msk = skull_strip_slice(hu)
                brain_imgs.append(b_img)
                brain_masks.append(b_msk)

            cy, cx, angle_deg = estimate_study_alignment(brain_imgs)
            aligned_brains = np.stack([align_slice(b, cy, cx, angle_deg, False) for b in brain_imgs], axis=0)
            aligned_masks = np.stack(
                [align_slice(m.astype(np.uint8), cy, cx, angle_deg, True) > 0 for m in brain_masks], axis=0
            )

            study_dict = {
                "slice_names": [r[1] for r in records],
                "slice_locations": [r[0] for r in records],
                "brain_slices": aligned_brains,
                "brain_masks": aligned_masks,
            }

            bgl_a_img, bgl_a_lbl, age_grp = self.atlas.get(age_val, "BGL")
            sgl_a_img, sgl_a_lbl, _ = self.atlas.get(age_val, "SGL")
            bgl_idx, sgl_idx = select_bgl_sgl_slices(study_dict, (bgl_a_img, bgl_a_lbl), (sgl_a_img, sgl_a_lbl))

            _, reg_bgl_lbl = register_atlas_to_slice(
                bgl_a_img, bgl_a_lbl, aligned_brains[bgl_idx], aligned_masks[bgl_idx]
            )
            _, reg_sgl_lbl = register_atlas_to_slice(
                sgl_a_img, sgl_a_lbl, aligned_brains[sgl_idx], aligned_masks[sgl_idx]
            )

            n = len(aligned_brains)
            bgl_slab = aligned_brains[[max(0, bgl_idx - 1), bgl_idx, min(n - 1, bgl_idx + 1)]]
            sgl_slab = aligned_brains[[max(0, sgl_idx - 1), sgl_idx, min(n - 1, sgl_idx + 1)]]

            rad_df = extract_patient_radiomics_df(bgl_slab, reg_bgl_lbl, sgl_slab, reg_sgl_lbl, age_val, detected_sex)
            scored_df = self._score_radiomics(rad_df)

            bgl_unet = predict_unet_mask(bgl_slab, self.unet_ckpt_path)
            sgl_unet = predict_unet_mask(sgl_slab, self.unet_ckpt_path)

            res = {
                "source": folder.name,
                "age": int(age_val),
                "age_grp": age_grp,
                "angle_deg": round(angle_deg, 1),
                "BGL": {
                    "brain": bgl_slab[1],
                    "lbl": reg_bgl_lbl,
                    "unet_prob": bgl_unet,
                    "slice_label": f"Slice #{bgl_idx + 1}/{n} (Z={records[bgl_idx][0]:.1f})",
                },
                "SGL": {
                    "brain": sgl_slab[1],
                    "lbl": reg_sgl_lbl,
                    "unet_prob": sgl_unet,
                    "slice_label": f"Slice #{sgl_idx + 1}/{n} (Z={records[sgl_idx][0]:.1f})",
                },
                "scored_df": scored_df,
            }
            self.after(0, lambda: self._on_analysis_done(res, "BGL"))
        except Exception as exc:
            self.after(0, lambda: self._on_analysis_error(str(exc)))

    def _run_single_pipeline(self, dcm_path: Path, level: str):
        try:
            hu, meta = read_dicom_slice(dcm_path)
            age_val = meta["age"] if meta.get("age") is not None else float(self.age_var.get() or 60)
            sex_val = meta.get("sex", "unknown")

            b_img, b_msk = skull_strip_slice(hu)
            if np.count_nonzero(b_msk) < 2000:
                raise RuntimeError("Tidak terdeteksi jaringan otak intrakranial pada slice DICOM ini.")

            cy, cx, angle_deg = estimate_study_alignment([b_img])
            aligned_b = align_slice(b_img, cy, cx, angle_deg, False)
            aligned_m = align_slice(b_msk.astype(np.uint8), cy, cx, angle_deg, True) > 0

            a_img, a_lbl, age_grp = self.atlas.get(age_val, level)
            _, reg_lbl = register_atlas_to_slice(a_img, a_lbl, aligned_b, aligned_m)
            slab = np.stack([aligned_b, aligned_b, aligned_b], axis=0)

            bgl_slab, bgl_lbl = (slab, reg_lbl) if level == "BGL" else (None, None)
            sgl_slab, sgl_lbl = (slab, reg_lbl) if level == "SGL" else (None, None)

            rad_df = extract_patient_radiomics_df(bgl_slab, bgl_lbl, sgl_slab, sgl_lbl, age_val, sex_val)
            scored_df = self._score_radiomics(rad_df)
            unet_prob = predict_unet_mask(slab, self.unet_ckpt_path)

            res = {
                "source": dcm_path.name,
                "age": int(age_val),
                "age_grp": age_grp,
                "angle_deg": round(angle_deg, 1),
                "BGL": (
                    {"brain": aligned_b, "lbl": reg_lbl, "unet_prob": unet_prob, "slice_label": dcm_path.name}
                    if level == "BGL"
                    else None
                ),
                "SGL": (
                    {"brain": aligned_b, "lbl": reg_lbl, "unet_prob": unet_prob, "slice_label": dcm_path.name}
                    if level == "SGL"
                    else None
                ),
                "scored_df": scored_df,
            }
            self.after(0, lambda: self._on_analysis_done(res, level))
        except Exception as exc:
            self.after(0, lambda: self._on_analysis_error(str(exc)))

    def _on_analysis_error(self, err_msg: str):
        self._set_busy(False, f"Gagal: {err_msg}")
        messagebox.showerror("Gagal Menganalisis DICOM", err_msg)

    def _on_analysis_done(self, res: dict, default_level: str):
        self.result = res
        self.age_var.set(str(res["age"]))
        self.view_level_var.set(default_level)
        self._set_busy(
            False,
            f"Selesai: {res['source']} | Usia {res['age']} thn (Atlas {res['age_grp']}) | "
            f"Koreksi rotasi kepala: {res['angle_deg']}°",
        )
        self._update_scores_and_table()
        self.render_visuals()

    def _update_scores_and_table(self):
        if not self.result:
            return
        df = self.result["scored_df"]
        n_regs_per_hemi = df[df["hemisphere"] == "R"]["region_id"].nunique()
        max_pts = 10 if n_regs_per_hemi == 10 else n_regs_per_hemi

        r_deduct = int(df[(df["hemisphere"] == "R") & (df["ai_pred"] == 1)].shape[0])
        l_deduct = int(df[(df["hemisphere"] == "L") & (df["ai_pred"] == 1)].shape[0])
        r_score = max_pts - r_deduct
        l_score = max_pts - l_deduct
        clin_score = min(r_score, l_score)

        self.score_big_label.config(text=f"ASPECTS:  {clin_score} / {max_pts}")
        self.hemi_score_label.config(
            text=f"Hemisfer Kanan: {r_score}/{max_pts}   |   Hemisfer Kiri: {l_score}/{max_pts}"
        )

        if max_pts == 10:
            if clin_score >= 6:
                self.triage_badge.config(
                    text="ASPECTS >= 6: Kerusakan iskemik awal terbatas (kandidat potensial terapi reperfusi).",
                    bg="#d4edda",
                    fg="#155724",
                )
            else:
                self.triage_badge.config(
                    text="ASPECTS < 6: Indikasi infark luas pada teritori MCA (perlu evaluasi klinis ketat).",
                    bg="#f8d7da",
                    fg="#721c24",
                )
        else:
            self.triage_badge.config(
                text=f"Mode slice tunggal ({self.view_level_var.get()}): menampilkan {max_pts} regio pada level ini. "
                "Gunakan 'Buka Folder Studi DICOM' untuk skor penuh 0-10.",
                bg="#fff3cd",
                fg="#856404",
            )

        # Isi tabel rincian regio (urutkan probabilitas tertinggi di atas)
        for item in self.tree.get_children():
            self.tree.delete(item)
        sorted_df = df.sort_values(["ai_pred", "ai_prob"], ascending=[False, False])
        for _, r in sorted_df.iterrows():
            code = str(r["region_name"]).split()[0]
            hemi_txt = "Kanan" if r["hemisphere"] == "R" else "Kiri"
            dhu = f"{r['asym_slab_hu_diff']:+.1f}"
            prob = f"{r['ai_prob']*100:.0f}%"
            st_txt = "ISKEMIK (-1)" if int(r["ai_pred"]) == 1 else "Normal"
            self.tree.insert("", tk.END, values=(code, hemi_txt, dhu, prob, st_txt))

    def render_visuals(self):
        if not self.result:
            return
        lv = self.view_level_var.get()
        lv_data = self.result.get(lv)
        if lv_data is None:
            return

        brain = lv_data["brain"]
        lbl = lv_data["lbl"]
        unet_prob = lv_data["unet_prob"]

        if "Stroke" in self.window_mode_var.get():
            norm_gray = np.clip((brain - 20.0) / 40.0, 0.0, 1.0)
        else:
            norm_gray = np.clip(brain / 65.0, 0.0, 1.0)

        gray_rgb = np.stack([norm_gray, norm_gray, norm_gray], axis=-1)
        lbl_rgb = colorize_aspects_labels(lbl)
        alpha = float(self.alpha_var.get())
        overlay = gray_rgb.copy()
        fg = lbl > 0
        overlay[fg] = (1.0 - alpha) * gray_rgb[fg] + alpha * lbl_rgb[fg]

        # Highlight regio yang diprediksi iskemik oleh Radiomics AI dengan kontur merah-putih
        df = self.result["scored_df"]
        affected_mask = np.zeros_like(lbl, dtype=bool)
        mid_x = lbl.shape[1] // 2
        for _, r in df[(df["level"] == lv) & (df["ai_pred"] == 1)].iterrows():
            h_mask = (np.arange(lbl.shape[1])[None, :] < mid_x) if r["hemisphere"] == "R" else (
                np.arange(lbl.shape[1])[None, :] >= mid_x
            )
            affected_mask |= (lbl == int(r["region_id"])) & h_mask

        self.fig.clear()
        ax1 = self.fig.add_subplot(1, 3, 1)
        ax2 = self.fig.add_subplot(1, 3, 2)
        ax3 = self.fig.add_subplot(1, 3, 3)

        ax1.imshow(norm_gray, cmap="gray", vmin=0, vmax=1)
        ax1.set_title(f"{lv} Skull-Stripped ({lv_data['slice_label']})", fontsize=10)
        ax1.axis("off")

        ax2.imshow(lbl_rgb)
        ax2.set_title(f"ASPECTS Atlas Regions (Age {self.result['age_grp']})", fontsize=10)
        ax2.axis("off")

        ax3.imshow(overlay)
        if np.any(affected_mask):
            ax3.contour(affected_mask, levels=[0.5], colors=["#ffffff"], linewidths=1.6, linestyles="--")
        if self.show_unet_var.get() and unet_prob is not None and np.any(unet_prob >= 0.5):
            ax3.contour(unet_prob >= 0.5, levels=[0.5], colors=["#00ffff"], linewidths=1.5)
        ax3.set_title("Overlay + AI Highlight (Putih=AI Regio, Cyan=U-Net)", fontsize=10)
        ax3.axis("off")

        self.fig.tight_layout(pad=0.6)
        self.canvas.draw_idle()

    def on_save_report_png(self):
        if not self.result:
            messagebox.showinfo("Info", "Belum ada hasil analisis untuk disimpan.")
            return
        save_path = filedialog.asksaveasfilename(
            title="Simpan Laporan Visual Auto-ASPECTS",
            defaultextension=".png",
            initialfile=f"AutoASPECTS_{self.result['source']}_{self.view_level_var.get()}.png",
            filetypes=[("PNG Image", "*.png")],
        )
        if save_path:
            self.fig.savefig(save_path, dpi=180, bbox_inches="tight")
            self.status_var.set(f"Laporan gambar disimpan ke: {save_path}")


if __name__ == "__main__":
    app = DoctorAutoAspectsGUI()
    app.mainloop()
