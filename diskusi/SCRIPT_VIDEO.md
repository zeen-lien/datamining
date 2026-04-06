# 🎬 Script Video Presentasi - Data Mining BTC OHLCV

---

## 📌 INTRO (sebelum buka notebook)

> "Halo, di video ini gw akan nunjukkin project Data Mining yang gw kerjain,
> judulnya **Prediksi Arah Harga Bitcoin menggunakan Machine Learning**.
> Jadi intinya kita mau prediksi, apakah harga BTC di jam berikutnya bakal naik atau turun,
> berdasarkan data historis OHLCV dari Binance Futures bulan Maret 2026.
> Kita bakal pake 3 algoritma — Decision Tree, Random Forest, sama Logistic Regression —
> terus kita bandingin hasilnya. Oke langsung aja."

---

## 📓 NOTEBOOK 01 — Data Collection

**Buka file:** `01_data_collection.ipynb`

---

> "Notebook pertama ini tentang pengumpulan data.
> Data yang kita pakai adalah data OHLCV BTC/USDT Futures dari Binance,
> timeframe 1 jam, periode 1 sampai 31 Maret 2026."

**Jalankan cell import, lalu cell `load_and_merge()`**

> "Di sini kita punya 31 file CSV, satu file per hari.
> Script ini menggabungkan semuanya jadi satu dataset,
> terus disimpan ke folder `data/raw/btc_ohlcv_raw.csv`."

**Tunjukkan output: `✅ Data berhasil digabung: 744 baris`**

> "Hasilnya 744 baris — itu sesuai ekspektasi karena Maret punya 31 hari
> dikali 24 jam sama dengan 744 candle."

**Jalankan cell `df.head(10)`**

> "Ini preview datanya. Kolom yang kita pakai ada 6:
> `open_time` itu timestamp-nya,
> terus `open`, `high`, `low`, `close` itu harga pembukaan, tertinggi, terendah, penutupan,
> dan `volume` itu volume trading-nya."

**Jalankan cell info dan describe**

> "Kita cek tipe data dan statistik dasarnya.
> Semua harga dalam satuan USDT, dan rentang waktunya
> dari 1 Maret sampai 31 Maret 2026 — data lengkap, tidak ada yang bolong."

---

## 📓 NOTEBOOK 02 — Preprocessing

**Buka file:** `02_preprocessing.ipynb`

---

> "Notebook kedua ini preprocessing — ini tahap yang paling penting
> karena kualitas data sangat nentuin hasil model nanti."

**Jalankan cell load data**

> "Kita load dulu raw data yang tadi udah kita simpan."

**Jalankan cell cleaning**

> "Pertama kita cleaning. Kita convert tipe data dulu —
> `open_time` kita ubah jadi datetime, harga-harga kita pastiin bertipe float.
> Terus kita cek missing values dan duplikat."

**Tunjukkan output missing values semua 0**

> "Hasilnya bersih — tidak ada missing values, tidak ada duplikat.
> Data sudah 744 baris siap diproses."

**Jalankan cell outlier**

> "Kita cek outlier pakai metode IQR.
> Kolom harga tidak ada outlier, tapi volume ada sekitar 64 baris yang outlier —
> ini wajar karena volume trading memang bisa spike tiba-tiba saat ada event besar di market."

**Jalankan cell feature engineering**

> "Nah ini bagian yang menarik — feature engineering.
> Kita tambah beberapa fitur baru yang relevan untuk prediksi harga:"

> "Pertama, `daily_return` — ini persentase perubahan harga dari open ke close dalam satu candle.
> Kedua, `price_range` — selisih high dan low, ini ngukur volatilitas.
> Ketiga dan keempat, `ma_7` dan `ma_21` — Moving Average 7 dan 21 periode,
> ini indikator tren yang umum dipakai di trading.
> Kelima, `rsi_14` — Relative Strength Index 14 periode,
> ini ngukur apakah harga overbought atau oversold.
> Keenam, `volume_change` — perubahan volume dari candle sebelumnya."

> "Dan yang paling penting, kita bikin kolom `label` sebagai target prediksi.
> Label 1 artinya harga jam berikutnya naik, label 0 artinya turun."

**Tunjukkan distribusi label**

> "Distribusinya cukup seimbang — 364 DOWN dan 360 UP.
> Ini bagus karena kalau tidak seimbang, model bisa bias ke satu kelas."

**Jalankan cell normalisasi dan split**

> "Terakhir kita normalisasi semua fitur pakai MinMaxScaler
> supaya semua nilai ada di rentang 0 sampai 1 —
> ini penting terutama untuk Logistic Regression yang sensitif terhadap skala data.
> Scaler-nya kita simpan supaya bisa dipakai lagi saat prediksi data baru."

> "Untuk split data, kita pakai 80% untuk training dan 20% untuk testing.
> Penting: kita tidak pakai random shuffle karena ini data time series —
> urutan waktu harus dijaga. Jadi train pakai data awal, test pakai data akhir."

> "Hasilnya 579 data training dan 145 data testing."

---

## 📓 NOTEBOOK 03 — Modeling

**Buka file:** `03_modeling.ipynb`

---

> "Notebook ketiga ini training model.
> Kita pakai 3 algoritma klasifikasi yang berbeda untuk dibandingkan."

**Jalankan cell load data dan split**

> "Kita load data yang sudah bersih, terus split lagi sesuai proporsi tadi."

**Jalankan cell Decision Tree**

> "Model pertama, Decision Tree dengan max_depth 5.
> Kita batasi kedalamannya supaya tidak overfitting."

**Tunjukkan classification report DT**

> "Hasilnya accuracy sekitar 53%.
> Lumayan, tapi Decision Tree cenderung terlalu fokus ke kelas DOWN."

**Jalankan cell Random Forest**

> "Model kedua, Random Forest dengan 100 pohon.
> Random Forest itu basically banyak Decision Tree yang digabung,
> hasilnya lebih stabil karena pakai voting dari banyak pohon."

**Tunjukkan classification report RF**

> "Ini yang terbaik — accuracy 61%, dan distribusi precision-recall-nya
> lebih seimbang antara kelas UP dan DOWN."

**Jalankan cell Logistic Regression**

> "Model ketiga, Logistic Regression.
> Ini model yang lebih sederhana, cocok sebagai baseline perbandingan."

**Tunjukkan classification report LR**

> "Accuracy-nya 54%, tapi recall untuk kelas UP sangat tinggi — 91%.
> Artinya model ini bagus mendeteksi UP tapi sering salah untuk DOWN."

**Jalankan cell ringkasan**

> "Kalau kita bandingkan ketiganya, Random Forest unggul di accuracy.
> Semua model sudah disimpan ke folder `output/models/` untuk dipakai di notebook berikutnya."

---

## 📓 NOTEBOOK 04 — Evaluasi & Visualisasi

**Buka file:** `04_evaluation.ipynb`

---

> "Notebook terakhir ini evaluasi lengkap dan visualisasi.
> Kita load semua model yang sudah ditraining tadi."

**Jalankan cell load dan tabel evaluasi**

> "Ini tabel evaluasi lengkap — ada Accuracy, Precision, Recall, dan F1-Score.
> Random Forest konsisten terbaik di semua metrik."

**Jalankan chart 1 — harga BTC**

> "Ini line chart harga BTC selama Maret 2026.
> Kita bisa lihat ada tren naik di awal bulan, terus ada koreksi di pertengahan."

**Jalankan chart 2 — distribusi label**

> "Distribusi label UP vs DOWN hampir seimbang,
> jadi model kita tidak bias ke salah satu kelas."

**Jalankan chart 3 — heatmap korelasi**

> "Heatmap ini nunjukkin korelasi antar fitur.
> `ma_7` dan `ma_21` punya korelasi tinggi satu sama lain — wajar karena keduanya berbasis close price.
> `rsi_14` dan `daily_return` punya korelasi yang lebih rendah dengan label,
> tapi tetap berkontribusi sebagai fitur."

**Jalankan chart 4 — confusion matrix**

> "Confusion matrix untuk ketiga model.
> Random Forest paling seimbang — tidak terlalu banyak false positive maupun false negative."

**Jalankan chart 5 — perbandingan accuracy**

> "Bar chart ini nunjukkin perbandingan accuracy secara visual.
> Random Forest 61%, Logistic Regression 54%, Decision Tree 53%."

**Jalankan chart 6 — feature importance**

> "Ini salah satu insight paling menarik — feature importance dari Random Forest.
> Fitur yang paling berpengaruh untuk prediksi adalah `daily_return` dan `price_range`,
> artinya pergerakan harga dalam satu candle dan volatilitasnya
> paling banyak ngasih informasi ke model."

**Jalankan chart 7 — actual vs predicted**

> "Terakhir, ini perbandingan prediksi vs aktual untuk 50 data terakhir.
> Kita bisa lihat model cukup mengikuti pola aktual,
> meskipun ada beberapa titik yang meleset — wajar untuk prediksi harga crypto."

**Jalankan cell kesimpulan**

> "Kesimpulannya, dari 3 model yang kita uji,
> **Random Forest adalah model terbaik** dengan accuracy 61%.
> Untuk prediksi harga crypto yang sangat volatile,
> angka ini cukup baik sebagai baseline.
> Ke depannya bisa ditingkatkan dengan menambah fitur,
> memperpanjang periode data, atau mencoba model yang lebih kompleks seperti LSTM."

---

## 📌 OUTRO

> "Oke itu tadi project Data Mining prediksi arah harga BTC.
> Kita udah ngelakuin mulai dari pengumpulan data, preprocessing, feature engineering,
> training 3 model, sampai evaluasi dan visualisasi.
> Semoga bermanfaat, terima kasih."

---

*Script ini dibuat sebagai panduan take video — boleh diparafrasekan, tidak harus kata per kata.*
