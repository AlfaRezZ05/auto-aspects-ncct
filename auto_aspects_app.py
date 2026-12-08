"""
Auto-ASPECTS Interactive Viewer (Desktop GUI)
Menampilkan hasil 3-panel persis seperti referensi ASPECTS-281 untuk setiap pasien CPAISD:
  [1] Patient Skull-Stripped NCCT (BGL / SGL)
  [2] 10-Region ASPECTS Segmentation Labels
  [3] Brain + ASPECTS Segmentation (+ kontur lesi CTP & prediksi ML jika sudah dilatih)

Jalankan:
    python3 auto_aspects_app.py
"""

from pathlib import Path
import pickle
import tkinter as tk
from tkinter import ttk

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from aspects_preprocessing import ASPECTS_REGION_NAMES
from aspects_registration import ASPECTS_COLORS, colorize_aspects_labels

PROJECT_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJECT_DIR / "processed_aspects"
CACHE_DIR = OUT_DIR / "cache"
DATASET_DIR = PROJECT_DIR / "Dataset" / "dataset"


class AutoAspectsViewer(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Auto-ASPECTS Clinical Viewer — 10-Region Atlas + ML Score")
        self.geometry("1420x820")

        self.summary_df = pd.read_csv(DATASET_DIR / "summary.csv")
        self.radiomics_df = (
            pd.read_csv(OUT_DIR / "aspects_radiomics_dataset.csv")
            if (OUT_DIR / "aspects_radiomics_dataset.csv").exists()
            else None
        )
        self.pred_df = (
            pd.read_csv(OUT_DIR / "radiomics_predictions_core.csv")
            if (OUT_DIR / "radiomics_predictions_core.csv").exists()
            else None
        )

        self.split_var = tk.StringVar(value="test")
        self.level_var = tk.StringVar(value="BGL")
        self.alpha_var = tk.DoubleVar(value=0.60)
        self.show_gt_var = tk.BooleanVar(value=True)
        self.current_uid: str | None = None

        self._build_ui()
        self.refresh_studies()

    def _build_ui(self):
        pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # Left controls
        left = ttk.Frame(pane, width=340)
        pane.add(left, weight=0)

        top_box = ttk.LabelFrame(left, text="1. Pilih Split & Level", padding=6)
        top_box.pack(fill=tk.X, pady=(0, 6))
        sp_row = ttk.Frame(top_box)
        sp_row.pack(fill=tk.X)
        ttk.Label(sp_row, text="Split:").pack(side=tk.LEFT)
        for sp in ("train", "val", "test"):
            ttk.Radiobutton(sp_row, text=sp, value=sp, variable=self.split_var, command=self.refresh_studies).pack(
                side=tk.LEFT, padx=6
            )

        lv_row = ttk.Frame(top_box)
        lv_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(lv_row, text="Level:").pack(side=tk.LEFT)
        for lv in ("BGL", "SGL"):
            ttk.Radiobutton(lv_row, text=lv, value=lv, variable=self.level_var, command=self.render_current).pack(
                side=tk.LEFT, padx=6
            )

        list_box = ttk.LabelFrame(left, text="2. Pilih Pasien CPAISD", padding=6)
        list_box.pack(fill=tk.BOTH, expand=True, pady=(0, 6))
        sb = ttk.Scrollbar(list_box, orient=tk.VERTICAL)
        self.listbox = tk.Listbox(list_box, yscrollcommand=sb.set, font=("Monospace", 9), exportselection=False)
        sb.config(command=self.listbox.yview)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.listbox.bind("<<ListboxSelect>>", self.on_select_study)

        opt_box = ttk.LabelFrame(left, text="3. Opsi Visualisasi", padding=6)
        opt_box.pack(fill=tk.X, pady=(0, 6))
        ttk.Checkbutton(
            opt_box, text="Tampilkan Kontur Core CTP (Cyan)", variable=self.show_gt_var, command=self.render_current
        ).pack(anchor=tk.W)
        ar = ttk.Frame(opt_box)
        ar.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(ar, text="Opacity:").pack(side=tk.LEFT)
        ttk.Scale(ar, from_=0.1, to=0.95, variable=self.alpha_var, command=lambda *_: self.render_current()).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=4
        )

        score_box = ttk.LabelFrame(left, text="4. Ringkasan Skor Auto-ASPECTS", padding=6)
        score_box.pack(fill=tk.X)
        self.score_text = tk.Text(score_box, height=11, wrap=tk.WORD, font=("Monospace", 9))
        self.score_text.pack(fill=tk.X)
        self.score_text.config(state=tk.DISABLED)

        # Right 3-panel canvas
        right = ttk.Frame(pane)
        pane.add(right, weight=1)
        self.fig = Figure(figsize=(11, 4.8), dpi=100, facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, right)
        toolbar.update()

    def refresh_studies(self):
        sp = self.split_var.get()
        sub = self.summary_df[self.summary_df["part"] == sp].reset_index(drop=True)
        self.displayed_uids = sub["name"].tolist()
        self.listbox.delete(0, tk.END)
        for _, r in sub.iterrows():
            uid = str(r["name"])
            self.listbox.insert(tk.END, f"...{uid[-10:]} | {r['sex']},{r['age']}y | {r['manufacturer']}")
        if self.displayed_uids:
            self.listbox.selection_set(0)
            self.on_select_study()

    def on_select_study(self, _evt=None):
        sel = self.listbox.curselection()
        if not sel:
            return
        self.current_uid = self.displayed_uids[sel[0]]
        self.render_current()

    def render_current(self):
        if not self.current_uid:
            return
        cache_path = CACHE_DIR / f"{self.current_uid}.npz"
        if not cache_path.exists():
            return
        c = np.load(cache_path)
        lv = self.level_var.get()
        brain = c[f"{lv.lower()}_brain_slab"][1].astype(np.float32)
        lbl = c[f"{lv.lower()}_aspects_lbl"]
        lesion = c[f"{lv.lower()}_lesion_slab"][1]
        age_grp = str(c["age_group"])
        sl_name = str(c[f"{lv.lower()}_slice_name"])

        row = self.summary_df[self.summary_df["name"] == self.current_uid].iloc[0]
        norm_gray = np.clip(brain / 65.0, 0.0, 1.0)
        gray_rgb = np.stack([norm_gray, norm_gray, norm_gray], axis=-1)
        lbl_rgb = colorize_aspects_labels(lbl)
        alpha = float(self.alpha_var.get())
        overlay = gray_rgb.copy()
        fg = lbl > 0
        overlay[fg] = (1.0 - alpha) * gray_rgb[fg] + alpha * lbl_rgb[fg]

        self.fig.clear()
        ax1 = self.fig.add_subplot(1, 3, 1)
        ax2 = self.fig.add_subplot(1, 3, 2)
        ax3 = self.fig.add_subplot(1, 3, 3)

        ax1.imshow(norm_gray, cmap="gray", vmin=0, vmax=1)
        ax1.set_title(f"{lv} - Age {row['age']} (Atlas {age_grp}, Slice {sl_name})", fontsize=10)
        ax1.axis("off")

        ax2.imshow(lbl_rgb)
        ax2.set_title("Segmentation Labels (10 ASPECTS)", fontsize=10)
        ax2.axis("off")

        ax3.imshow(overlay)
        if self.show_gt_var.get() and np.any(lesion == 1):
            ax3.contour(lesion == 1, levels=[0.5], colors=["#00ffff"], linewidths=1.4)
        ax3.set_title("Patient Brain + ASPECTS Segmentation", fontsize=10)
        ax3.axis("off")

        self.fig.tight_layout(pad=0.6)
        self.canvas.draw_idle()
        self._update_score_panel(row)

    def _update_score_panel(self, row):
        lines = [
            f"Pasien : {row['sex']}, {row['age']} thn | {row['device']}",
            f"NIHSS  : {row['nihss']} | Onset: {row['time']}h",
            "-" * 38,
        ]
        if self.radiomics_df is not None:
            sub = self.radiomics_df[self.radiomics_df["study_uid"] == self.current_uid]
            for hemi, label in [("R", "Hemisfer Kanan"), ("L", "Hemisfer Kiri ")]:
                hs = sub[sub["hemisphere"] == hemi]
                gt_aff = hs[hs["core_slab_frac"] >= 0.10]["region_name"].tolist()
                lines.append(f"{label} GT CTP ASPECTS: {10 - len(gt_aff)}/10")
                if gt_aff:
                    lines.append("  Core: " + ", ".join(x.split()[0] for x in gt_aff))

        if self.pred_df is not None:
            psub = self.pred_df[self.pred_df["study_uid"] == self.current_uid]
            lines.append("-" * 38)
            for hemi, label in [("R", "ML Pred Kanan "), ("L", "ML Pred Kiri  ")]:
                hs = psub[psub["hemisphere"] == hemi]
                pr_aff = hs[hs["radiomics_pred"] == 1]["region_name"].tolist()
                lines.append(f"{label} Auto-ASPECTS  : {10 - len(pr_aff)}/10")
                if pr_aff:
                    lines.append("  Pred: " + ", ".join(x.split()[0] for x in pr_aff))
        else:
            lines.append("\n(Jalankan train_radiomics_ml.py untuk melihat skor prediksi ML di sini)")

        self.score_text.config(state=tk.NORMAL)
        self.score_text.delete("1.0", tk.END)
        self.score_text.insert("1.0", "\n".join(lines))
        self.score_text.config(state=tk.DISABLED)


if __name__ == "__main__":
    app = AutoAspectsViewer()
    app.mainloop()
