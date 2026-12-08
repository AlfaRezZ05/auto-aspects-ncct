# Auto-ASPECTS NCCT

Sistem **Auto-ASPECTS** (*Alberta Stroke Program Early CT Score*) objektif berbasis **Non-Contrast CT (NCCT)** dan **Age-Specific CT Atlas (`ASPECTS-281`)** untuk membantu mengurangi subjektivitas penilaian visual dokter pada pasien stroke iskemik hiperakut.

## Fitur Utama
1. **Preprocessing & Skull Stripping** (`aspects_preprocessing.py`): CT Brain Windowing (`0–80 HU`), pembuangan tengkorak berbasis *Euclidean Distance Transform*, dan koreksi kemiringan kepala (*Midline Symmetry Alignment*).
2. **Seleksi Slice BGL/SGL & Deformable Registration** (`aspects_registration.py`): Otomatis memilih slice *Basal Ganglia Level* (BGL) & *Supraganglionic Level* (SGL) serta memetakan 10 regio ASPECTS (`C, L, IC, I, M1–M6`) sesuai kelompok usia pasien.
3. **Radiomics Hemispheric Asymmetry ML** (`train_radiomics_ml.py`): Ekstraksi fitur HU & tekstur serta asimetri Kiri-Kanan dengan 5-Fold *Patient GroupKFold CV* (Logistic Regression, RBF SVM, Random Forest, HistGradientBoosting, MLP).
4. **Deep Learning 2D Multi-Window U-Net** (`train_unet_aspects.py`): Segmentasi lesi stroke 4-channel 2.5D dengan *Mixed Precision (FP16)* (dioptimalkan untuk GPU 4GB VRAM).
5. **Aplikasi GUI Interaktif**:
   - `doctor_auto_aspects_gui.py`: **GUI Klinis untuk Dokter** — input langsung folder studi DICOM atau 1 file `.dcm`, otomatis *skull-strip*, pilih BGL/SGL, petakan 10 regio, dan hitung skor Auto-ASPECTS + tabel Explainable AI.
   - `auto_aspects_app.py`: Viewer 3-panel BGL/SGL + skor Auto-ASPECTS untuk dataset CPAISD terproses.
   - `cpaisd_viewer.py`: Viewer slice-by-slice NCCT & mask CPAISD.

## Instalasi & Persiapan Lingkungan

1. **Clone repositori**
   ```bash
   git clone https://github.com/<USERNAME_GITHUB_ANDA>/auto-aspects-ncct.git
   cd auto-aspects-ncct
   ```

2. **Buat virtual environment & install dependencies**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate        # Linux/macOS
   # .venv\Scripts\activate         # Windows

   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *(Jika menggunakan GPU NVIDIA untuk `train_unet_aspects.py`, pastikan PyTorch terpasang dengan dukungan CUDA sesuai versi driver Anda.)*

## Cara Menjalankan
```bash
# 1. Jalankan GUI Klinis untuk Dokter (input DICOM langsung)
python3 doctor_auto_aspects_gui.py

# 2. (Opsional) Training ulang model Radiomics Asymmetry ML
python3 train_radiomics_ml.py

# 3. (Opsional) Training 2D Multi-Window U-Net di GPU (hemat VRAM <1.5GB dengan FP16)
python3 train_unet_aspects.py --target core --epochs 35 --batch-size 8

# 4. Jalankan aplikasi GUI Auto-ASPECTS (dataset cache CPAISD)
python3 auto_aspects_app.py
```
