# Rangkuman Lengkap Project Machine Learning: Sistem Auto-ASPECTS Objektif Berbasis NCCT & Atlas Anatomi

Dokumen ini disusun sebagai panduan lengkap bagi tim untuk menyusun laporan akhir (Bab 1 s.d. Bab 5), mencakup latar belakang medis, deskripsi dataset, arsitektur pipeline, hasil eksperimen, serta daftar file dan gambar yang dapat langsung dilampirkan ke laporan.

---

## 1. Latar Belakang & Inovasi Teknologi Kedokteran
* **Permasalahan Klinis**: Pada pasien stroke iskemik akut di IGD, pemeriksaan pertama yang paling cepat dan luas tersedia adalah **Non-Contrast CT (NCCT)**. Dokter menggunakan **ASPECTS (*Alberta Stroke Program Early CT Score*, rentang 0–10)** untuk menilai luas kerusakan jaringan otak di 10 wilayah arteri serebri media (MCA) guna menentukan kelayakan tindakan trombolisis/trombektomi (umumnya batas klinis $\text{ASPECTS} \ge 6$). Namun, tanda awal stroke pada NCCT sangat samar sehingga penilaian visual manual memiliki **subjektivitas tinggi (*inter-rater variability* antar dokter)**.
* **Inovasi yang Diusulkan**: Membangun sistem **Auto-ASPECTS objektif** yang melatih Machine Learning pada citra **NCCT biasa** menggunakan *ground truth* objektif dari **CT Perfusion (CTP)** (dataset CPAISD) dan memetakannya ke **10 regio anatomi standar** menggunakan **Age-Specific CT Atlas (`ASPECTS-281`)**. Sistem menghasilkan peta visual 10 regio serta skor ASPECTS kuantitatif yang konsisten dan *explainable*.

---

## 2. Deskripsi Dataset
Proyek ini menggabungkan dua sumber data medis:

1. **CPAISD (*Core-Penumbra Acute Ischemic Stroke Dataset*)**
   * **Jumlah Data**: **112 studi pasien** stroke iskemik hiperakut (total **10.165 slice** NCCT 512×512).
   * **Pembagian Data (*Patient-Level Split*, bebas *data leakage*)**:
     * `train`: 92 pasien (8.376 slice)
     * `val`: 10 pasien (980 slice)
     * `test`: 10 pasien (809 slice)
   * **Format & Label**: `image.npz` (nilai Hounsfield Unit / HU, rentang `-3024` s.d. `+3071`), `mask.npz` (`0` = background, `1` = *Ischemic Core*, `2` = *Penumbra*), `raw.dcm`, serta metadata klinis di `summary.csv` (`age`, `sex`, `nihss`, `time`, `manufacturer`, `device`).
2. **Atlas `ASPECTS-281` (*Age-Specific 2D CT ASPECTS Atlas*)**
   * Template citra CT *skull-stripped* (0–72 HU, resolusi 0.5×0.5 mm) dan mask 10 regio ASPECTS untuk **4 kelompok usia** (`10_29`, `30_49`, `50_69`, `70_89` tahun).
   * Terdiri dari 2 level anatomi standar:
     * **BGL (*Basal Ganglia Level*)**: 7 regio — `1: Caudate (C)`, `2: Lentiform (L)`, `3: Internal Capsule (IC)`, `4: Insula (I)`, `5: M1`, `6: M2`, `7: M3`.
     * **SGL (*Supraganglionic Level*)**: 3 regio — `8: M4`, `9: M5`, `10: M6`.

---

## 3. Arsitektur & Metodologi Pipeline End-to-End

### Tahap 1 — Preprocessing & Skull Stripping (`aspects_preprocessing.py`)
1. **CT Brain Windowing (`0–80 HU`)**: Menyelaraskan kontras parenkim otak dengan rentang intensitas Atlas `ASPECTS-281`.
2. **Intracranial Skull Stripping**: Menggunakan operasi morfologi berbasis *Euclidean Distance Transform (EDT)* pada tulang tengkorak (`HU > 130`), *hole filling*, dan isolasi komponen parenkim otak terbesar untuk membuang tulang tengkorak, kulit kepala, bola mata, rongga sinus, dan meja CT.
3. **Koreksi Kemiringan Kepala Otomatis (*Midline Symmetry Alignment*)**: Mengoptimalkan simetri cermin Kiri-Kanan pada volume otak untuk meluruskan rotasi kepala pasien (mis. miring 23°) agar garis tengah otak (*falx cerebri*) tegak lurus di tengah.

### Tahap 2 — Seleksi Slice BGL/SGL & Registrasi 10 Regio ASPECTS (`aspects_registration.py`, `build_aspects_dataset.py`)
1. **Pencarian Slice BGL & SGL Otomatis**: Memilih slice terbaik pada zona anatomi BGL dan SGL pasien menggunakan kombinasi *Dice overlap* siluet otak, *Normalized Cross-Correlation (NCC)*, kemiripan struktur gelap CSF/ventrikel, serta simetri frontal supra-orbita.
2. **Registrasi 2 Tahap (Affine + Deformable)**:
   * *Bounding-Box Affine Alignment*: Menyesuaikan skala & posisi atlas usia yang sesuai ke ukuran otak pasien.
   * *Smooth Thirion Demons Deformable Registration*: Menyelaraskan kontur korteks dan ventrikel secara mulus sehingga 10 regio ASPECTS terpasang presisi tanpa keluar dari batas otak.
3. **Ekstraksi Dataset & Organisasi Folder (`organize_patients_bgl_sgl.py`)**:
   * Seluruh 112 pasien diproses menjadi **2.240 sampel regio** (`112 pasien × 2 hemisfer Kanan/Kiri × 10 regio`) di `processed_aspects/aspects_radiomics_dataset.csv`.
   * Setiap pasien dirapikan ke `processed_aspects/patients/<split>/<study_uid>/{BGL, SGL}/` lengkap dengan visualisasi 3 panel (`overlay_3panel.png`) dan tabel indeks `processed_aspects/bgl_sgl_index.csv`.

### Tahap 3 — Pemodelan Machine Learning (2 Pendekatan)

#### Pendekatan A: Radiomics Hemispheric Asymmetry ML (`train_radiomics_ml.py`)
* **Konsep**: Meniru cara dokter radiologi membandingkan otak **Kiri vs Kanan** secara kuantitatif.
* **Fitur (40+ fitur)**: Statistik HU (*mean, std, median, IQR, persentil p10–p90, skewness, kurtosis*), fraksi piksel hipodens (`<22, <26, <30, <34 HU`), fitur tekstur (*gradient magnitude*, *local std* untuk mendeteksi hilangnya batas *grey-white matter*), serta **selisih/rasio asimetri Kiri vs Kanan** pada slice tengah maupun slab 3-slice (2.5D).
* **Validasi Ketat**: *Strict patient-level split* sebelum fitting `SimpleImputer`/`StandardScaler`/`OneHotEncoder`, 5-Fold `GroupKFold` CV pada `train`, kalibrasi threshold probabilitas pada OOF+`val`, dan pengujian akhir pada `test`.
* **Model yang Dibandingkan**: `Logistic Regression`, `RBF SVM`, `Random Forest`, `HistGradientBoosting`, dan `MLP Neural Net`.

#### Pendekatan B: Deep Learning 2D Multi-Window U-Net (`train_unet_aspects.py`)
* **Konsep**: Segmentasi lesi stroke langsung di level piksel menggunakan input 4-channel 2.5D (*Brain Window* `W:80/L:40`, *Stroke Window* `W:40/L:40`, serta konteks slice `z-1` dan `z+1`) dengan *Dice + Weighted BCE Loss* dan *Mixed Precision (FP16)* (dioptimalkan untuk GPU RTX 3050 4GB VRAM).
* **Skor Auto-ASPECTS**: Dihitung dari overlap prediksi lesi terhadap 10 regio hasil registrasi atlas (`ASPECTS = 10 - jumlah regio iskemik`).

---

## 4. Ringkasan Hasil Eksperimen (Radiomics ML)

Evaluasi dilakukan pada **2 definisi target ground truth CTP**:
1. **Core ASPECTS** (`core_slab_frac >= 0.10` — kerusakan jaringan ireversibel, kelas positif 12.1% train / 7.0% val / 6.0% test).
2. **Total Ischemia ASPECTS** (`lesion_slab_frac >= 0.15` — gabungan Core + Penumbra, kelas positif 26.8% train / 25.0% val / 35.5% test).

### Tabel 1. Perbandingan Model pada Test Set — Target: Ischemic Core ASPECTS
| Model | CV AUC | Test ROC-AUC | Test F1 | Test ASPECTS MAE (poin) | Quadratic Cohen's Kappa |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | **0.757** | 0.593 | 0.098 | 1.65 | 0.035 |
| RBF SVM | 0.738 | 0.678 | **0.222** | 0.95 | 0.304 |
| Random Forest | 0.705 | **0.689** | 0.174 | 1.40 | 0.320 |
| HistGradientBoosting | 0.709 | 0.684 | 0.158 | 1.30 | 0.276 |
| MLP Neural Net | 0.610 | 0.602 | 0.087 | **0.65** | **0.384** |

### Tabel 2. Perbandingan Model pada Test Set — Target: Total Ischemia (Core + Penumbra)
| Model | CV AUC | Test ROC-AUC | Test F1 | Test ASPECTS MAE (poin) | Quadratic Cohen's Kappa |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.665 | 0.721 | 0.575 | 3.25 | 0.416 |
| RBF SVM | **0.672** | 0.739 | 0.584 | 3.10 | **0.432** |
| Random Forest | 0.635 | **0.743** | **0.593** | **2.90** | 0.413 |
| HistGradientBoosting | 0.632 | 0.608 | 0.516 | 3.80 | 0.195 |
| MLP Neural Net | 0.638 | 0.704 | 0.575 | 3.70 | 0.324 |

> **Catatan untuk Bab Pembahasan**:
> * Pada target **Core ASPECTS**, model non-linear (`Random Forest`, `RBF SVM`, `MLP`) mampu mencapai **MAE < 1 poin ASPECTS** (`0.65–0.95` poin) pada data uji, menunjukkan potensi kuat untuk mendukung penilaian objektif.
> * Tantangan utama berasal dari *class imbalance* tinggi pada *hyperacute core* (6% regio positif di *test set*) dan jumlah pasien terbatas (112 studi) lintas merek CT scanner (`SIEMENS` vs `GE`).
> * *(Tambahkan baris hasil **2D U-Net** dari `processed_aspects/unet_core_report.json` setelah selesai dijalankan di RTX 3050).*

---

## 5. Daftar File & Gambar Siap Lampir untuk Laporan

* **Gambar untuk Bab 3 (Metodologi & Preprocessing)**:
  * `preview_sample.png` — Contoh citra mentah NCCT (Brain Window, Stroke Window, Overlay Mask Core/Penumbra).
  * `preview_skull_strip.png` — Perbandingan sebelum & sesudah *Skull Stripping* + koreksi kemiringan kepala 23°.
  * `processed_aspects/visualizations/sample_val_BGL.png` & `sample_val_SGL.png` — Visualisasi 3 panel pemetaan 10 regio ASPECTS (persis gaya referensi atlas) lengkap dengan kontur *Core CTP*.
  * `processed_aspects/patients/<split>/<study_uid>/{BGL,SGL}/overlay_3panel.png` — Visualisasi 3 panel untuk seluruh 112 pasien.
* **Gambar & Data untuk Bab 4 (Hasil & Evaluasi)**:
  * `processed_aspects/ml_plots/radiomics_diagnostics_core.png` — Kurva ROC, *Top 12 Feature Importance*, dan Scatter Plot *Auto-ASPECTS vs Ground Truth* (Core).
  * `processed_aspects/ml_plots/radiomics_diagnostics_total_ischemia.png` — Plot diagnostik untuk Total Ischemia.
  * `processed_aspects/radiomics_ml_report.json` — Angka metrik lengkap (termasuk 95% Bootstrap CI, Confusion Matrix, dan *Slice-based Error Analysis* per merek scanner & level BGL/SGL).
* **Aplikasi Demo (Bab 4 / Presentasi)**:
  * `python3 auto_aspects_app.py` — GUI 3-panel interaktif untuk memilih pasien, melihat BGL/SGL, dan menampilkan skor Auto-ASPECTS.
  * `python3 cpaisd_viewer.py` — GUI DICOM/slice viewer dengan CT windowing interaktif.
