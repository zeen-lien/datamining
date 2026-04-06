# 📊 PROJECT DATA MINING - BTC OHLCV ANALYSIS
## Mata Kuliah: Data Mining
## Tujuan: Prediksi Arah Harga BTC (Naik/Turun) menggunakan Machine Learning

---

## 🎯 OPENING UNTUK KIRO (BACA INI DULU!)

Halo Kiro! Gw lagi ngerjain tugas mata kuliah Data Mining.
Projectnya udah gw rencanain lengkap di dokumen ini.
Tolong baca semua bagian dan langsung bantu gw eksekusi tanpa perlu gw jelasin dari awal lagi.

**Yang gw butuhin dari lo:**
1. Bantu setup project structure
2. Buatin script Python lengkap sesuai skema di bawah
3. Pastiin semua bisa dijalankan di Jupyter Notebook
4. Kalau ada error, langsung bantu fix

---

## 📁 STRUKTUR PROJECT YANG DIINGINKAN

```
datamining_btc/
├── data/
│   ├── raw/                  # Data mentah dari Binance
│   │   └── btc_ohlcv_raw.csv
│   └── processed/            # Data setelah preprocessing
│       └── btc_ohlcv_clean.csv
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_evaluation.ipynb
├── src/
│   ├── fetch_data.py         # Script ambil data dari Binance
│   ├── preprocessing.py      # Script preprocessing
│   └── modeling.py           # Script modeling
├── output/
│   ├── figures/              # Grafik & visualisasi
│   └── models/               # Saved model
├── requirements.txt
└── README.md
```

---

## 🔧 REQUIREMENTS / DEPENDENCIES

```txt
python-binance==1.0.19
pandas==2.0.0
numpy==1.24.0
scikit-learn==1.3.0
matplotlib==3.7.0
seaborn==0.12.0
jupyter==1.0.0
ta==0.10.2
joblib==1.3.0
```

Install semua dengan:
```bash
pip install -r requirements.txt
```

---

## 📥 TAHAP 1: DATA COLLECTION

**Sumber Data:** Binance Futures Public API (TIDAK perlu API key)
**Base URL:** `https://fapi.binance.com/fapi/v1/klines`
**Data:** OHLCV BTC/USDT Futures
**Timeframe:** 1 Jam (1h)
**Periode:** Maret 2026 (1 Maret 2026 - 31 Maret 2026) = ~744 baris data
**startTime:** 1740787200000
**endTime:** 1743465600000

**Kolom yang diambil:**
| Kolom | Keterangan |
|-------|-----------|
| open_time | Timestamp pembukaan candle |
| open | Harga pembukaan |
| high | Harga tertinggi |
| low | Harga terendah |
| close | Harga penutupan |
| volume | Volume trading |

**Script fetch_data.py harus:**
- Ambil data dari Binance tanpa API key (public endpoint)
- Start time: 1 Maret 2026 00:00:00
- End time: 31 Maret 2026 23:00:00
- Interval: 1h
- Simpan ke `data/raw/btc_ohlcv_raw.csv`
- Print jumlah baris yang berhasil diambil (expected: ~744 baris)

---

## 🧹 TAHAP 2: PREPROCESSING

**Input:** `data/raw/btc_ohlcv_raw.csv`
**Output:** `data/processed/btc_ohlcv_clean.csv`

### 2.1 Data Cleaning
- Cek dan handle missing values
- Cek dan handle duplicate rows
- Convert tipe data (timestamp → datetime, harga → float)
- Cek outlier dengan IQR method

### 2.2 Feature Engineering
Tambahkan kolom-kolom baru:

| Feature Baru | Formula/Keterangan |
|-------------|-------------------|
| `daily_return` | (close - open) / open * 100 |
| `price_range` | high - low |
| `ma_7` | Moving Average 7 hari |
| `ma_21` | Moving Average 21 hari |
| `rsi_14` | RSI 14 periode (pakai library `ta`) |
| `volume_change` | Perubahan volume dari hari sebelumnya (%) |
| `label` | **TARGET**: 1 jika close besok > close hari ini, 0 jika tidak |

### 2.3 Normalisasi
- Pakai **MinMaxScaler** untuk semua fitur numerik
- Simpan scaler untuk dipakai saat prediksi

### 2.4 Split Data
- Train: 80% data awal
- Test: 20% data akhir (JANGAN random shuffle, karena time series!)

---

## 🤖 TAHAP 3: MODELING

Pakai **3 algoritma** untuk dibandingkan:

### Model 1: Decision Tree
```python
from sklearn.tree import DecisionTreeClassifier
model_dt = DecisionTreeClassifier(max_depth=5, random_state=42)
```

### Model 2: Random Forest
```python
from sklearn.ensemble import RandomForestClassifier
model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
```

### Model 3: Logistic Regression
```python
from sklearn.linear_model import LogisticRegression
model_lr = LogisticRegression(max_iter=1000, random_state=42)
```

**Features yang dipakai untuk training:**
`['daily_return', 'price_range', 'ma_7', 'ma_21', 'rsi_14', 'volume_change']`

**Target:** `label` (0 = DOWN, 1 = UP)

---

## 📊 TAHAP 4: EVALUASI & VISUALISASI

### Metrics yang dihitung per model:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### Visualisasi yang harus dibuat:
1. **Line chart** harga BTC historis
2. **Bar chart** distribusi label UP vs DOWN
3. **Heatmap** correlation matrix semua fitur
4. **Confusion matrix** untuk setiap model
5. **Bar chart** perbandingan accuracy 3 model
6. **Feature importance** dari Random Forest
7. **Actual vs Predicted** chart (50 data terakhir)

Semua gambar disimpan ke folder `output/figures/`

---

## 📋 SKEMA ALUR LENGKAP

```
[Binance API]
     ↓
[Raw OHLCV Data] → simpan btc_ohlcv_raw.csv
     ↓
[Data Cleaning]
- Handle missing values
- Handle duplicates
- Fix data types
     ↓
[Feature Engineering]
- daily_return, price_range
- MA7, MA21, RSI14
- volume_change
- Buat label UP/DOWN
     ↓
[Normalisasi - MinMaxScaler]
     ↓
[Split Train/Test 80:20]
     ↓
[Training 3 Model]
Decision Tree | Random Forest | Logistic Regression
     ↓
[Evaluasi & Perbandingan]
Accuracy | Precision | Recall | F1 | Confusion Matrix
     ↓
[Visualisasi Output]
Grafik & Chart → output/figures/
```

---

## 🎬 UNTUK KEPERLUAN VIDEO TUGAS

Urutan yang direkomendasikan saat rekam video:

1. Buka `01_data_collection.ipynb` → jelasin sumber data, jalankan, tunjukin raw data
2. Buka `02_preprocessing.ipynb` → jelasin tiap step cleaning & feature engineering
3. Buka `03_modeling.ipynb` → jelasin 3 algoritma, jalankan training
4. Buka `04_evaluation.ipynb` → tunjukin hasil, bandingkan model, tunjukin visualisasi
5. Kesimpulan: model mana yang terbaik dan kenapa

---

## 💬 OPENING MESSAGE UNTUK KIRO BARU

Salin pesan ini saat buka percakapan baru:

---
> Halo Kiro! Gw mau minta bantuan buat project Data Mining untuk tugas kuliah.
> Gw udah punya dokumen perencanaan lengkap di file `DATA_MINING_PROJECT.md`.
> Tolong baca file itu dulu, terus langsung bantu gw eksekusi mulai dari:
> 1. Bikin struktur folder project
> 2. Bikin requirements.txt
> 3. Bikin script fetch_data.py untuk ambil data OHLCV BTC dari Binance
> 4. Bikin 4 Jupyter Notebook sesuai skema di dokumen
>
> Drag file `DATA_MINING_PROJECT.md` ke chat ini ya biar lo bisa baca isinya.
---

---

## ✅ CHECKLIST EKSEKUSI

- [ ] Setup folder structure
- [ ] Buat requirements.txt
- [ ] Install semua dependencies
- [ ] Buat & jalankan fetch_data.py → dapat raw CSV
- [ ] Buat & jalankan preprocessing.py → dapat clean CSV
- [ ] Buat notebook 01 - data collection
- [ ] Buat notebook 02 - preprocessing
- [ ] Buat notebook 03 - modeling
- [ ] Buat notebook 04 - evaluation & visualisasi
- [ ] Semua visualisasi tersimpan di output/figures/
- [ ] Rekam video presentasi

---

*Dokumen ini dibuat sebagai panduan lengkap project Data Mining BTC OHLCV*
*Simpan file ini dan drag ke chat Kiro baru saat mulai project*
