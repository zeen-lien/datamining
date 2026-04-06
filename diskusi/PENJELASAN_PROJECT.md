# Project Data Mining — Prediksi Arah Harga BTC
### Template & Dokumentasi Lengkap

---

## Tentang Project Ini

Project ini adalah tugas mata kuliah Data Mining yang membangun sistem prediksi
arah harga Bitcoin menggunakan machine learning.

**Pertanyaan yang dijawab:**
> Bisakah kita memprediksi apakah harga BTC satu jam ke depan akan naik atau turun,
> hanya berdasarkan data historis harga dan volume?

**Jawaban:** Bisa, dengan akurasi ~61% menggunakan Random Forest.

---

## Identitas Project

| | |
|---|---|
| **Nama** | Zaini Leon Musthofa Kamal |
| **NIM** | 231240001455 |
| **Mata Kuliah** | Data Mining — Semester 6 |
| **Program Studi** | Teknik Informatika |
| **Fakultas** | Sains dan Teknologi |
| **Universitas** | UNISNU Jepara |

---

## Struktur Folder Project

```
dm/
├── data/                              # Data mentah harian (31 file CSV)
│   └── BTCUSDT-1h-2026-03-*.csv
│
└── datamining_btc/
    ├── data/
    │   ├── raw/
    │   │   └── btc_ohlcv_raw.csv      # Hasil gabungan 31 file CSV
    │   └── processed/
    │       └── btc_ohlcv_clean.csv    # Data setelah preprocessing
    ├── notebooks/
    │   ├── 00_opening.ipynb           # Halaman pembuka & identitas
    │   ├── 01_data_collection.ipynb   # Pengumpulan & penggabungan data
    │   ├── 02_preprocessing.ipynb     # Cleaning & feature engineering
    │   ├── 03_modeling.ipynb          # Training 3 model ML
    │   └── 04_evaluation.ipynb        # Evaluasi, visualisasi & kesimpulan
    ├── src/
    │   ├── fetch_data.py              # Script gabungkan CSV harian
    │   ├── preprocessing.py           # Script preprocessing lengkap
    │   └── modeling.py                # Script training & visualisasi
    ├── output/
    │   ├── figures/                   # 7 grafik hasil visualisasi
    │   └── models/                    # Model .pkl yang sudah dilatih
    └── requirements.txt
```

---

## Dataset

- **Sumber:** Binance Futures (BTC/USDT)
- **Timeframe:** 1 jam per candle
- **Periode:** 1 Maret 2026 — 31 Maret 2026
- **Jumlah data mentah:** 744 baris (31 hari × 24 jam)
- **Jumlah data setelah preprocessing:** 724 baris (berkurang karena rolling window & shift)

Setiap baris data berisi:

| Kolom | Keterangan |
|---|---|
| `waktu_buka` | Timestamp pembukaan candle |
| `harga_buka` | Harga BTC saat candle dimulai |
| `harga_tertinggi` | Harga tertinggi selama 1 jam |
| `harga_terendah` | Harga terendah selama 1 jam |
| `harga_tutup` | Harga BTC saat candle selesai |
| `volume` | Jumlah BTC yang diperdagangkan |

---

## Alur Kerja Lengkap

```
[31 File CSV Harian]
        ↓
[Notebook 01 — Pengumpulan Data]
  → Gabungkan semua file jadi btc_ohlcv_raw.csv
        ↓
[Notebook 02 — Preprocessing]
  → Data Cleaning (missing values, duplikat, outlier IQR)
  → Feature Engineering (6 fitur baru + label)
  → Normalisasi MinMaxScaler
  → Split Train 80% / Test 20% (tidak diacak — time series)
        ↓
[Notebook 03 — Modeling]
  → Training Decision Tree
  → Training Random Forest
  → Training Logistic Regression
        ↓
[Notebook 04 — Evaluasi & Visualisasi]
  → Tabel metrik (Akurasi, Presisi, Recall, F1-Score)
  → 7 Grafik visualisasi
  → Kesimpulan model terbaik
```

---

## Tahap 1 — Pengumpulan Data (Notebook 01)

Data tersedia dalam 31 file CSV terpisah (satu per hari).
Script `fetch_data.py` membaca semua file, menggabungkannya, menghapus duplikat,
lalu menyimpan hasilnya ke `data/raw/btc_ohlcv_raw.csv`.

**Output:** 744 baris data mentah siap diproses.

---

## Tahap 2 — Preprocessing (Notebook 02)

### 2A. Data Cleaning

Tiga hal yang dicek:
- **Missing values** → tidak ada
- **Duplikat** → tidak ada
- **Outlier (metode IQR)** → volume memiliki 64 baris outlier (wajar, karena spike volume di market)

Outlier volume dibiarkan karena merupakan data nyata, bukan error.

### 2B. Feature Engineering

Data mentah hanya punya harga dan volume — belum cukup untuk model belajar pola.
Kita tambahkan 6 fitur baru:

| Fitur | Formula | Keterangan |
|---|---|---|
| `imbal_hasil_harian` | (close - open) / open × 100 | Persentase perubahan harga dalam 1 jam |
| `rentang_harga` | high - low | Ukuran volatilitas per candle |
| `ma_7` | rolling mean 7 periode | Tren jangka pendek |
| `ma_21` | rolling mean 21 periode | Tren jangka menengah |
| `rsi_14` | RSI 14 periode (library `ta`) | Indikator overbought / oversold |
| `perubahan_volume` | pct_change volume | Perubahan volume vs candle sebelumnya |

Dan kolom **`label`** sebagai target prediksi:
- `1` = harga jam berikutnya **NAIK**
- `0` = harga jam berikutnya **TURUN**

Distribusi label: **364 TURUN vs 360 NAIK** — hampir seimbang, bagus untuk training.

### 2C. Normalisasi

Semua fitur dinormalisasi ke rentang 0–1 menggunakan `MinMaxScaler`.
Scaler disimpan ke `output/models/scaler.pkl` untuk digunakan saat prediksi data baru.

### 2D. Split Data

- **Train:** 80% data awal = 579 baris
- **Test:** 20% data akhir = 145 baris
- Data **tidak diacak** karena time series — urutan waktu harus dijaga

---

## Tahap 3 — Modeling (Notebook 03)

Tiga algoritma dilatih dan dibandingkan:

### Decision Tree
```python
DecisionTreeClassifier(max_depth=5, random_state=42)
```
Bekerja seperti flowchart — membuat serangkaian pertanyaan bercabang
sampai mencapai kesimpulan NAIK atau TURUN.
`max_depth=5` membatasi kedalaman untuk mencegah overfitting.

### Random Forest
```python
RandomForestClassifier(n_estimators=100, random_state=42)
```
Gabungan dari 100 Decision Tree. Prediksi diambil dari voting mayoritas.
Lebih stabil karena tidak bergantung pada satu pohon saja.

### Logistic Regression
```python
LogisticRegression(max_iter=1000, random_state=42)
```
Model matematis yang mencari garis pemisah terbaik antara kelas NAIK dan TURUN.
Digunakan sebagai baseline perbandingan.

> `random_state=42` dipakai di semua model agar hasil selalu sama setiap kali dijalankan.

---

## Tahap 4 — Evaluasi & Visualisasi (Notebook 04)

### Hasil Evaluasi

| Model | Akurasi | Presisi | Recall | F1-Score |
|---|---|---|---|---|
| Decision Tree | 0.5310 | 0.5238 | 0.1594 | 0.2444 |
| **Random Forest** | **0.6138** | **0.5844** | **0.6522** | **0.6164** |
| Logistic Regression | 0.5448 | 0.5122 | 0.9130 | 0.6562 |

### Penjelasan Metrik

| Metrik | Artinya |
|---|---|
| **Akurasi** | Dari semua prediksi, berapa persen yang benar |
| **Presisi** | Dari semua yang diprediksi NAIK, berapa persen yang beneran NAIK |
| **Recall** | Dari semua yang beneran NAIK, berapa persen yang berhasil terdeteksi |
| **F1-Score** | Keseimbangan antara presisi dan recall |

### Kenapa Random Forest Terbaik?

- **Decision Tree** terlalu condong ke kelas TURUN (recall NAIK hanya 16%)
- **Logistic Regression** terlalu agresif prediksi NAIK (recall 91% tapi presisi rendah)
- **Random Forest** paling seimbang di semua metrik

### 7 Visualisasi yang Dibuat

| No | File | Isi |
|---|---|---|
| 1 | `1_harga_btc.png` | Line chart harga BTC historis Maret 2026 |
| 2 | `2_distribusi_label.png` | Bar chart distribusi label NAIK vs TURUN |
| 3 | `3_matriks_korelasi.png` | Heatmap korelasi antar fitur |
| 4 | `4_confusion_matrix.png` | Confusion matrix ketiga model |
| 5 | `5_perbandingan_akurasi.png` | Bar chart perbandingan akurasi |
| 6 | `6_feature_importance.png` | Feature importance dari Random Forest |
| 7 | `7_aktual_vs_prediksi.png` | Aktual vs prediksi 50 data terakhir |

### Feature Importance (dari Random Forest)

Urutan fitur dari yang paling berpengaruh:
1. `imbal_hasil_harian` — pergerakan harga dalam satu candle
2. `rentang_harga` — volatilitas per jam
3. `rsi_14` — kondisi overbought/oversold
4. `ma_7` dan `ma_21` — tren jangka pendek dan menengah
5. `perubahan_volume` — kontribusi paling kecil

---

## Kesimpulan

**Model terbaik: Random Forest dengan akurasi 61%.**

Untuk aset kripto yang sangat volatile, angka ini cukup baik sebagai baseline —
jauh di atas tebak-tebakan acak yang hanya 50%.

Pengembangan ke depan:
- Tambah periode data (lebih dari 1 bulan)
- Tambah fitur eksternal (sentimen berita, data on-chain)
- Coba model deep learning seperti LSTM yang dirancang khusus untuk time series

---

## Cara Menjalankan Project

### 1. Install dependencies
```bash
pip install -r datamining_btc/requirements.txt
```

### 2. Jalankan Jupyter
```bash
jupyter notebook
```

### 3. Urutan notebook
```
00_opening.ipynb          → Buka dulu, tampilkan identitas project
01_data_collection.ipynb  → Gabungkan data CSV harian
02_preprocessing.ipynb    → Cleaning & feature engineering
03_modeling.ipynb         → Training 3 model
04_evaluation.ipynb       → Evaluasi, visualisasi & kesimpulan
```

Jalankan setiap notebook dari atas ke bawah secara berurutan.

---

## Apa Itu Tugas Data Mining?

Data Mining adalah proses menggali pola, informasi, dan pengetahuan yang berguna
dari sekumpulan data yang besar. Dalam konteks tugas kuliah, biasanya kamu diminta untuk:

1. **Mengumpulkan data** — dari file CSV, database, API, atau sumber lainnya
2. **Melakukan preprocessing** — membersihkan data, menangani nilai kosong, outlier, dan membuat fitur baru
3. **Membangun model machine learning** — melatih algoritma untuk belajar pola dari data
4. **Mengevaluasi model** — mengukur seberapa baik model bekerja dengan metrik yang tepat
5. **Visualisasi** — menyajikan hasil dalam bentuk grafik yang mudah dipahami

Intinya: **ambil data → olah → latih model → ukur hasilnya → presentasikan.**

---

## Jenis Tugas Data Mining yang Umum

| Jenis | Contoh Topik | Algoritma yang Cocok |
|---|---|---|
| **Klasifikasi** | Prediksi naik/turun harga, deteksi spam, diagnosis penyakit | Decision Tree, Random Forest, Logistic Regression, SVM |
| **Regresi** | Prediksi harga rumah, prediksi suhu | Linear Regression, Random Forest Regressor |
| **Clustering** | Segmentasi pelanggan, pengelompokan berita | K-Means, DBSCAN |
| **Asosiasi** | Rekomendasi produk, market basket analysis | Apriori, FP-Growth |

Project ini menggunakan pendekatan **klasifikasi** — memprediksi apakah harga naik atau turun.

---

## Dependencies Project Ini (Tema OHLCV / Harga Saham / Kripto)

Berikut library yang digunakan beserta fungsinya masing-masing:

```txt
pandas==2.0.0
numpy==1.24.0
scikit-learn==1.3.0
matplotlib==3.7.0
seaborn==0.12.0
jupyter==1.0.0
ta==0.10.2
joblib==1.3.0
```

| Library | Fungsi dalam Project Ini |
|---|---|
| `pandas` | Membaca CSV, manipulasi dataframe, operasi kolom |
| `numpy` | Operasi matematika dan array |
| `scikit-learn` | Training model (Decision Tree, Random Forest, Logistic Regression), MinMaxScaler, metrik evaluasi |
| `matplotlib` | Membuat semua grafik dan visualisasi |
| `seaborn` | Heatmap korelasi dan confusion matrix yang lebih rapi |
| `jupyter` | Menjalankan notebook `.ipynb` di browser |
| `ta` | Menghitung indikator teknikal seperti RSI — **khusus untuk data harga saham/kripto** |
| `joblib` | Menyimpan dan memuat model yang sudah dilatih (.pkl) |

> **Catatan untuk teman:** Library `ta` hanya relevan jika topikmu berkaitan dengan
> data harga saham, kripto, atau aset keuangan lainnya.
> Jika topikmu berbeda (misalnya data kesehatan, cuaca, atau penjualan),
> kamu tidak perlu install `ta` dan cukup buat fitur sendiri sesuai domain datamu.

Install semua dengan:
```bash
pip install -r datamining_btc/requirements.txt
```

---

## Untuk Teman yang Ingin Menggunakan Template Ini

Jika kamu ingin menggunakan project ini sebagai template dengan data dan topik berbeda,
berikut yang perlu disesuaikan:

### 1. Siapkan data kamu
Letakkan file CSV di folder `data/`. Format minimal yang dibutuhkan:
- Harus punya kolom fitur (angka) dan satu kolom target (label yang ingin diprediksi)
- Jika data harian/per jam, pastikan ada kolom waktu

### 2. Sesuaikan `fetch_data.py`
Ubah pola nama file sesuai nama file CSV kamu:
```python
daftar_file = sorted(glob.glob(os.path.join(lokasi_data_mentah, 'NAMA_FILE_*.csv')))
```
Jika datamu hanya satu file, tidak perlu fungsi gabung — langsung baca saja dengan `pd.read_csv()`.

### 3. Sesuaikan `preprocessing.py`
- Ganti nama kolom sesuai data kamu
- Ganti atau hapus fitur yang tidak relevan (RSI dan Moving Average hanya untuk data harga)
- Buat fitur baru yang sesuai dengan domain datamu
- Sesuaikan kolom `label` — logika 1/0 tergantung apa yang ingin diprediksi

### 4. `modeling.py` dan notebook 03
Algoritma Decision Tree, Random Forest, dan Logistic Regression bersifat **general** —
bisa dipakai untuk hampir semua jenis data klasifikasi tanpa perlu banyak perubahan.
Cukup sesuaikan nama variabel fitur dan target.

### 5. Update identitas
Ganti nama, NIM, dan informasi akademik di `00_opening.ipynb` dan bagian penutup `04_evaluation.ipynb`.

### Hal penting yang jangan sampai salah
- Jangan gunakan random shuffle saat split data time series (data berurutan waktu)
- Untuk data yang tidak time series (misalnya data pasien, data penjualan per transaksi),
  boleh pakai `train_test_split` dengan `shuffle=True`
- `random_state=42` bisa diganti angka lain, tapi pastikan konsisten di semua model
- Pastikan distribusi label tidak terlalu timpang — kalau sangat tidak seimbang,
  pertimbangkan teknik oversampling seperti SMOTE

---

*Dokumentasi ini dibuat sebagai panduan lengkap dan template project Data Mining.*
*Clone repo ini, sesuaikan data dan topiknya, dan project siap dijalankan.*
