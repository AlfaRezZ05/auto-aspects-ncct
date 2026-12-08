"""
CPAISD Interactive CT Viewer (Desktop GUI)
Aplikasi interaktif untuk membuka, memilih studi/pasien, menggulir slice CT,
mengatur CT Windowing (Brain/Stroke/Custom), dan menampilkan overlay mask
Core & Penumbra secara dinamis.

Jalankan:
    python3 cpaisd_viewer.py
"""

import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "Dataset" / "dataset"

CT_PRESETS = {
    "Brain (W:80, L:40)": (80, 40),
    "Stroke (W:40, L:40)": (40, 40),
    "Subdural (W:200, L:80)": (200, 80),
    "Bone (W:2000, L:400)": (2000, 400),
    "Full HU (W:4000, L:0)": (4000, 0),
}


def apply_ct_window(image_hu: np.ndarray, window_width: float, window_level: float) -> np.ndarray:
    """Konversi nilai Hounsfield Unit (HU) ke [0, 1] berdasarkan Window Width & Level."""
    w = max(float(window_width), 1.0)
    low = window_level - w / 2.0
    high = window_level + w / 2.0
    return np.clip((image_hu - low) / (high - low), 0.0, 1.0)


def create_overlay(
    gray_img: np.ndarray,
    mask: np.ndarray,
    show_core: bool = True,
    show_penumbra: bool = True,
    alpha: float = 0.45,
) -> np.ndarray:
    """Buat citra RGB dengan overlay mask Core (merah) dan Penumbra (kuning)."""
    rgb = np.stack([gray_img, gray_img, gray_img], axis=-1).copy()
    if show_core:
        core = mask == 1
        if np.any(core):
            rgb[core] = (1.0 - alpha) * rgb[core] + alpha * np.array([1.0, 0.15, 0.15])
    if show_penumbra:
        penumbra = mask == 2
        if np.any(penumbra):
            rgb[penumbra] = (1.0 - alpha) * rgb[penumbra] + alpha * np.array([1.0, 0.85, 0.10])
    return np.clip(rgb, 0.0, 1.0)


class CPAISDViewerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CPAISD CT & Mask Viewer — Stroke / ASPECTS Explorer")
        self.geometry("1380x840")
        self.minsize(1080, 680)

        self.dataset_dir: Path = DEFAULT_DATASET_DIR
        self.summary_df: pd.DataFrame | None = None
        self.studies: list[str] = []
        self.slice_dirs: list[Path] = []
        self.current_study: str | None = None
        self.current_image: np.ndarray | None = None
        self.current_mask: np.ndarray | None = None
        self.current_meta: dict = {}

        # State variables
        self.split_var = tk.StringVar(value="train")
        self.search_var = tk.StringVar(value="")
        self.preset_var = tk.StringVar(value="Brain (W:80, L:40)")
        self.ww_var = tk.IntVar(value=80)
        self.wl_var = tk.IntVar(value=40)
        self.alpha_var = tk.DoubleVar(value=0.45)
        self.show_core_var = tk.BooleanVar(value=True)
        self.show_penumbra_var = tk.BooleanVar(value=True)
        self.view_mode_var = tk.StringVar(value="side_by_side")
        self.slice_idx_var = tk.IntVar(value=0)

        self._build_ui()
        self._bind_shortcuts()

        if self.dataset_dir.exists():
            self.load_dataset(self.dataset_dir)
        else:
            self.status_var.set("Folder dataset default tidak ditemukan. Klik 'Pilih Folder Dataset'.")

    def _build_ui(self):
        # Main container
        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # === LEFT PANEL (CONTROLS) ===
        left_frame = ttk.Frame(main_pane, width=360)
        main_pane.add(left_frame, weight=0)

        # Dataset Folder Picker
        folder_box = ttk.LabelFrame(left_frame, text="1. Dataset & Split", padding=6)
        folder_box.pack(fill=tk.X, pady=(0, 6))

        btn_row = ttk.Frame(folder_box)
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="Pilih Folder Dataset...", command=self.choose_dataset_folder).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Button(btn_row, text="Buka File .npz...", command=self.open_single_npz).pack(
            side=tk.LEFT, padx=(4, 0)
        )

        self.folder_label = ttk.Label(
            folder_box, text=str(self.dataset_dir), wraplength=330, foreground="#555"
        )
        self.folder_label.pack(fill=tk.X, pady=(4, 4))

        split_row = ttk.Frame(folder_box)
        split_row.pack(fill=tk.X)
        ttk.Label(split_row, text="Split:").pack(side=tk.LEFT)
        for sp in ("train", "val", "test"):
            ttk.Radiobutton(
                split_row, text=sp, value=sp, variable=self.split_var, command=self.refresh_study_list
            ).pack(side=tk.LEFT, padx=6)

        # Study Selector
        study_box = ttk.LabelFrame(left_frame, text="2. Pilih Pasien / Study", padding=6)
        study_box.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        search_row = ttk.Frame(study_box)
        search_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(search_row, text="Cari:").pack(side=tk.LEFT)
        search_entry = ttk.Entry(search_row, textvariable=self.search_var)
        search_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        self.search_var.trace_add("write", lambda *_: self.filter_study_list())

        list_frame = ttk.Frame(study_box)
        list_frame.pack(fill=tk.BOTH, expand=True)
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL)
        self.study_listbox = tk.Listbox(
            list_frame, yscrollcommand=scrollbar.set, exportselection=False, font=("Monospace", 9)
        )
        scrollbar.config(command=self.study_listbox.yview)
        self.study_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.study_listbox.bind("<<ListboxSelect>>", self.on_study_selected)

        # Slice Navigation
        slice_box = ttk.LabelFrame(left_frame, text="3. Navigasi Slice", padding=6)
        slice_box.pack(fill=tk.X, pady=(0, 6))

        self.slice_info_label = ttk.Label(slice_box, text="Slice: - / -")
        self.slice_info_label.pack(anchor=tk.W)

        self.slice_slider = ttk.Scale(
            slice_box, from_=0, to=0, orient=tk.HORIZONTAL, command=self.on_slice_slider
        )
        self.slice_slider.pack(fill=tk.X, pady=2)

        nav_btns = ttk.Frame(slice_box)
        nav_btns.pack(fill=tk.X)
        ttk.Button(nav_btns, text="< Prev", width=8, command=lambda: self.step_slice(-1)).pack(
            side=tk.LEFT
        )
        ttk.Button(nav_btns, text="Next >", width=8, command=lambda: self.step_slice(1)).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Button(
            nav_btns, text="Lompat ke Slice Lesi", command=self.jump_to_lesion_slice
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # Windowing & Overlay Controls
        win_box = ttk.LabelFrame(left_frame, text="4. CT Window & Mask Overlay", padding=6)
        win_box.pack(fill=tk.X, pady=(0, 6))

        preset_row = ttk.Frame(win_box)
        preset_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(preset_row, text="Preset:").pack(side=tk.LEFT)
        preset_cb = ttk.Combobox(
            preset_row,
            textvariable=self.preset_var,
            values=list(CT_PRESETS.keys()),
            state="readonly",
        )
        preset_cb.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))
        preset_cb.bind("<<ComboboxSelected>>", self.on_preset_changed)

        # WW slider
        ww_row = ttk.Frame(win_box)
        ww_row.pack(fill=tk.X)
        self.ww_label = ttk.Label(ww_row, text="Width (W): 80", width=16)
        self.ww_label.pack(side=tk.LEFT)
        ttk.Scale(
            ww_row, from_=10, to=2500, variable=self.ww_var, command=self.on_window_changed
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # WL slider
        wl_row = ttk.Frame(win_box)
        wl_row.pack(fill=tk.X)
        self.wl_label = ttk.Label(wl_row, text="Level (L): 40", width=16)
        self.wl_label.pack(side=tk.LEFT)
        ttk.Scale(
            wl_row, from_=-500, to=600, variable=self.wl_var, command=self.on_window_changed
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Mask toggles
        mask_row = ttk.Frame(win_box)
        mask_row.pack(fill=tk.X, pady=(4, 2))
        ttk.Checkbutton(
            mask_row, text="Core (Merah)", variable=self.show_core_var, command=self.render_current
        ).pack(side=tk.LEFT)
        ttk.Checkbutton(
            mask_row,
            text="Penumbra (Kuning)",
            variable=self.show_penumbra_var,
            command=self.render_current,
        ).pack(side=tk.LEFT, padx=(8, 0))

        # Opacity slider
        alpha_row = ttk.Frame(win_box)
        alpha_row.pack(fill=tk.X)
        ttk.Label(alpha_row, text="Opacity Mask:", width=16).pack(side=tk.LEFT)
        ttk.Scale(
            alpha_row,
            from_=0.0,
            to=1.0,
            variable=self.alpha_var,
            command=lambda *_: self.render_current(),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # View Mode
        mode_row = ttk.Frame(win_box)
        mode_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(mode_row, text="Tampilan:").pack(side=tk.LEFT)
        ttk.Radiobutton(
            mode_row,
            text="Berdampingan",
            value="side_by_side",
            variable=self.view_mode_var,
            command=self.render_current,
        ).pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(
            mode_row,
            text="Tunggal (Besar)",
            value="single",
            variable=self.view_mode_var,
            command=self.render_current,
        ).pack(side=tk.LEFT, padx=4)

        # Clinical & Slice Info
        info_box = ttk.LabelFrame(left_frame, text="5. Info Klinis & Statistik Slice", padding=6)
        info_box.pack(fill=tk.X)
        self.info_text = tk.Text(info_box, height=6, wrap=tk.WORD, font=("Monospace", 9))
        self.info_text.pack(fill=tk.X)
        self.info_text.config(state=tk.DISABLED)

        # === RIGHT PANEL (MATPLOTLIB VIEWER) ===
        right_frame = ttk.Frame(main_pane)
        main_pane.add(right_frame, weight=1)

        self.fig = Figure(figsize=(9, 6), dpi=100, facecolor="#181818")
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, right_frame)
        toolbar.update()

        # Scroll wheel on canvas to change slices
        self.canvas.mpl_connect("scroll_event", self.on_mouse_scroll)

        # Status bar
        self.status_var = tk.StringVar(value="Siap. Gunakan Scroll Mouse atau tombol panah untuk ganti slice.")
        ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W).pack(
            fill=tk.X, side=tk.BOTTOM
        )

    def _bind_shortcuts(self):
        self.bind("<Left>", lambda _: self.step_slice(-1))
        self.bind("<Right>", lambda _: self.step_slice(1))
        self.bind("<Up>", lambda _: self.step_slice(1))
        self.bind("<Down>", lambda _: self.step_slice(-1))

    def choose_dataset_folder(self):
        folder = filedialog.askdirectory(
            title="Pilih Folder Dataset CPAISD (yang berisi train/val/test)",
            initialdir=str(self.dataset_dir if self.dataset_dir.exists() else Path.home()),
        )
        if folder:
            self.load_dataset(Path(folder))

    def open_single_npz(self):
        file_path = filedialog.askopenfilename(
            title="Pilih file image.npz",
            initialdir=str(self.dataset_dir if self.dataset_dir.exists() else Path.home()),
            filetypes=[("NumPy Archive", "*.npz"), ("All files", "*.*")],
        )
        if not file_path:
            return
        p = Path(file_path)
        try:
            data = np.load(p)
            key = "image" if "image" in data.files else data.files[0]
            self.current_image = data[key]

            mask_path = p.parent / "mask.npz"
            if mask_path.exists():
                mdata = np.load(mask_path)
                mkey = "mask" if "mask" in mdata.files else mdata.files[0]
                self.current_mask = mdata[mkey]
            else:
                self.current_mask = np.zeros_like(self.current_image, dtype=np.uint8)

            meta_path = p.parent / "metadata.json"
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    self.current_meta = json.load(f)
            else:
                self.current_meta = {}

            self.current_study = p.parent.parent.name
            self.slice_dirs = [p.parent]
            self.slice_slider.config(from_=0, to=0)
            self.slice_idx_var.set(0)
            self.slice_info_label.config(text=f"File: {p.parent.name}/{p.name}")
            self.render_current()
            self.status_var.set(f"Membuka file: {p}")
        except Exception as exc:
            messagebox.showerror("Gagal Membuka File", str(exc))

    def load_dataset(self, folder: Path):
        if not (folder / "train").exists() and not (folder / "val").exists():
            messagebox.showwarning(
                "Struktur Folder",
                f"Folder '{folder}' tidak memiliki subfolder train/val/test.",
            )
            return
        self.dataset_dir = folder
        self.folder_label.config(text=str(self.dataset_dir))

        summary_path = self.dataset_dir / "summary.csv"
        if summary_path.exists():
            self.summary_df = pd.read_csv(summary_path)
        else:
            self.summary_df = None

        self.refresh_study_list()

    def refresh_study_list(self):
        split_dir = self.dataset_dir / self.split_var.get()
        if not split_dir.exists():
            self.studies = []
            self.study_listbox.delete(0, tk.END)
            return

        self.studies = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
        self.filter_study_list()

        if self.study_listbox.size() > 0:
            self.study_listbox.selection_set(0)
            self.on_study_selected()

    def filter_study_list(self):
        query = self.search_var.get().strip().lower()
        self.study_listbox.delete(0, tk.END)
        self._displayed_studies = []

        for uid in self.studies:
            label = uid
            if self.summary_df is not None:
                row = self.summary_df[self.summary_df["name"] == uid]
                if not row.empty:
                    r = row.iloc[0]
                    short_uid = uid[-10:]
                    label = f"...{short_uid} | {r['sex']},{r['age']}y | NIHSS:{r['nihss']}"
            if query in uid.lower() or query in label.lower():
                self._displayed_studies.append(uid)
                self.study_listbox.insert(tk.END, label)

    def on_study_selected(self, _event=None):
        sel = self.study_listbox.curselection()
        if not sel:
            return
        uid = self._displayed_studies[sel[0]]
        self.current_study = uid
        study_dir = self.dataset_dir / self.split_var.get() / uid

        self.slice_dirs = sorted(p for p in study_dir.iterdir() if p.is_dir())
        n_slices = len(self.slice_dirs)
        if n_slices == 0:
            return

        self.slice_slider.config(from_=0, to=max(0, n_slices - 1))
        mid = n_slices // 2
        self.load_slice_index(mid)
        self.status_var.set(f"Study dimuat: {uid} ({n_slices} slices)")

    def load_slice_index(self, idx: int):
        if not self.slice_dirs:
            return
        idx = max(0, min(idx, len(self.slice_dirs) - 1))
        self.slice_idx_var.set(idx)
        self.slice_slider.set(idx)

        sdir = self.slice_dirs[idx]
        self.current_image = np.load(sdir / "image.npz")["image"]
        self.current_mask = np.load(sdir / "mask.npz")["mask"]
        meta_path = sdir / "metadata.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.current_meta = json.load(f)
        else:
            self.current_meta = {}

        loc = self.current_meta.get("slice_location", "N/A")
        self.slice_info_label.config(
            text=f"Slice: {idx + 1} / {len(self.slice_dirs)}  (Folder: {sdir.name}, Z={loc})"
        )
        self.render_current()

    def on_slice_slider(self, value):
        if not self.slice_dirs:
            return
        idx = int(round(float(value)))
        if idx != self.slice_idx_var.get():
            self.load_slice_index(idx)

    def step_slice(self, delta: int):
        if not self.slice_dirs:
            return
        self.load_slice_index(self.slice_idx_var.get() + delta)

    def on_mouse_scroll(self, event):
        if event.button == "up":
            self.step_slice(1)
        elif event.button == "down":
            self.step_slice(-1)

    def jump_to_lesion_slice(self):
        if not self.slice_dirs:
            return
        best_idx = -1
        best_pixels = 0
        for i, sdir in enumerate(self.slice_dirs):
            m = np.load(sdir / "mask.npz")["mask"]
            cnt = int(np.sum(m > 0))
            if cnt > best_pixels:
                best_pixels = cnt
                best_idx = i
        if best_idx >= 0:
            self.load_slice_index(best_idx)
            self.status_var.set(
                f"Melompat ke slice lesi terbesar: {self.slice_dirs[best_idx].name} ({best_pixels} px)"
            )
        else:
            messagebox.showinfo("Info", "Tidak ditemukan piksel lesi pada studi ini.")

    def on_preset_changed(self, _event=None):
        ww, wl = CT_PRESETS[self.preset_var.get()]
        self.ww_var.set(ww)
        self.wl_var.set(wl)
        self.on_window_changed()

    def on_window_changed(self, _val=None):
        ww = int(round(float(self.ww_var.get())))
        wl = int(round(float(self.wl_var.get())))
        self.ww_label.config(text=f"Width (W): {ww}")
        self.wl_label.config(text=f"Level (L): {wl}")
        self.render_current()

    def _update_info_panel(self):
        lines = []
        if self.current_study and self.summary_df is not None:
            row = self.summary_df[self.summary_df["name"] == self.current_study]
            if not row.empty:
                r = row.iloc[0]
                lines.append(f"Device : {r['device']}")
                lines.append(f"Pasien : {r['sex']}, {r['age']} thn | NIHSS: {r['nihss']}")
                lines.append(f"Onset  : {r['time']} jam | DSA: {r['dsa']} | Lethal: {r['lethality']}")
        if self.current_image is not None and self.current_mask is not None:
            core_px = int(np.sum(self.current_mask == 1))
            pen_px = int(np.sum(self.current_mask == 2))
            lines.append(
                f"HU     : [{self.current_image.min():.0f}, {self.current_image.max():.0f}] "
                f"| Shape: {self.current_image.shape}"
            )
            lines.append(f"Core   : {core_px} px  |  Penumbra: {pen_px} px")

        self.info_text.config(state=tk.NORMAL)
        self.info_text.delete("1.0", tk.END)
        self.info_text.insert("1.0", "\n".join(lines))
        self.info_text.config(state=tk.DISABLED)

    def render_current(self):
        if self.current_image is None or self.current_mask is None:
            return

        ww = float(self.ww_var.get())
        wl = float(self.wl_var.get())
        alpha = float(self.alpha_var.get())

        win_img = apply_ct_window(self.current_image, ww, wl)
        overlay = create_overlay(
            win_img,
            self.current_mask,
            show_core=self.show_core_var.get(),
            show_penumbra=self.show_penumbra_var.get(),
            alpha=alpha,
        )

        self.fig.clear()
        if self.view_mode_var.get() == "side_by_side":
            ax1 = self.fig.add_subplot(1, 2, 1)
            ax2 = self.fig.add_subplot(1, 2, 2)
            ax1.imshow(win_img, cmap="gray", vmin=0, vmax=1)
            ax1.set_title(f"NCCT (W:{int(ww)}, L:{int(wl)})", color="white", fontsize=11)
            ax1.axis("off")

            ax2.imshow(overlay)
            ax2.set_title("Overlay (Merah=Core, Kuning=Penumbra)", color="white", fontsize=11)
            ax2.axis("off")
        else:
            ax = self.fig.add_subplot(1, 1, 1)
            ax.imshow(overlay)
            ax.set_title(
                f"NCCT + Overlay (W:{int(ww)}, L:{int(wl)})", color="white", fontsize=12
            )
            ax.axis("off")

        self.fig.tight_layout(pad=0.8)
        self.canvas.draw_idle()
        self._update_info_panel()


if __name__ == "__main__":
    app = CPAISDViewerApp()
    app.mainloop()
