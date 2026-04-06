# Laporan Penjelasan Project Data Mining BTC
### Dari awal sampai akhir, dalam bahasa manusia

---

## Intinya kita ngapain sih?

Kita mau jawab satu pertanyaan sederhana:

> **"Kalau sekarang harga Bitcoin segini, satu jam lagi kira-kira naik atau turun?"**

Untuk jawab itu, kita pakai data historis harga BTC selama sebulan penuh (Maret 2026),
terus kita latih komputer buat belajar pola dari data itu,
dan akhirnya komputer bisa prediksi sendiri.

---

## TAHAP 1 — Ngumpulin Data (Notebook 01)

Kita punya 31 file CSV, satu file per hari selama Maret 2026.
Tiap file isinya data harga BTC per jam — jadi total ada **744 baris data** (31 hari × 24 jam).

Setiap baris isinya:
- `waktu_buka` → jam berapa candle ini dimulai
- `harga_buka` → harga BTC pas candle mulai
- `harga_tertinggi` → harga tertinggi selama 1 jam itu
- `harga_terendah` → harga terendah selama 1 jam itu
- `harga_tutup` → harga BTC pas candle selesai
- `volume` → seberapa banyak BTC yang diperjualbelikan

Yang kita lakuin di tahap ini cuma **menggabungkan** 31 file itu jadi satu file besar.
Hasilnya disimpan sebagai `btc_ohlcv_raw.csv` — ini data mentahnya.

---

## TAHAP 2 — Bersihin dan Olah Data (Notebook 02)

Data mentah itu belum bisa langsung dipakai. Kita perlu bersihin dan tambahin informasi baru.

### 2A. Pembersihan Data

Kita cek dulu:
- Ada ngga nilai yang kosong? → **Tidak ada**
- Ada ngga data yang duplikat? → **Tidak ada**
- Ada ngga data yang aneh (outlier)? → **Volume ada 64 baris yang outlier**

Outlier di volume itu wajar — kadang ada momen tertentu di market yang bikin volume
tiba-tiba melonjak drastis (misalnya berita besar, likuidasi massal, dll).
Kita biarkan saja karena itu data nyata, bukan kesalahan.

### 2B. Rekayasa Fitur (Feature Engineering)

Ini bagian paling penting. Data mentah cuma punya harga buka/tutup/tinggi/rendah dan volume.
Itu kurang cukup buat model belajar. Jadi kita **tambahkan fitur-fitur baru** yang lebih informatif:

| Fitur Baru | Artinya |
|---|---|
| `imbal_hasil_harian` | Berapa persen harga berubah dari buka ke tutup dalam 1 jam |
| `rentang_harga` | Selisih harga tertinggi dan terendah — ukuran seberapa volatile jam itu |
| `ma_7` | Rata-rata harga tutup 7 jam terakhir — ngasih tau tren jangka pendek |
| `ma_21` | Rata-rata harga tutup 21 jam terakhir — ngasih tau tren jangka menengah |
| `rsi_14` | Indikator apakah harga lagi overbought (terlalu mahal) atau oversold (terlalu murah) |
| `perubahan_volume` | Naik atau turunnya volume dibanding jam sebelumnya |

Dan yang paling penting, kita bikin kolom **`label`** sebagai jawaban yang ingin diprediksi:
- `label = 1` → harga jam berikutnya **NAIK**
- `label = 0` → harga jam berikutnya **TURUN**

Hasilnya distribusi labelnya hampir seimbang: **364 TURUN vs 360 NAIK**.
Ini bagus — kalau tidak seimbang, model bisa malas dan selalu tebak satu kelas saja.

### 2C. Normalisasi

Setiap fitur punya skala yang beda-beda. `rentang_harga` bisa ribuan dolar,
sementara `imbal_hasil_harian` cuma angka kecil seperti 0.5 atau -1.2.

Kalau dibiarkan, model bisa salah fokus ke fitur yang angkanya besar.
Makanya semua fitur kita **normalisasi ke rentang 0 sampai 1** pakai MinMaxScaler.

### 2D. Pembagian Data

Data kita bagi dua:
- **80% pertama (579 baris)** → untuk melatih model
- **20% terakhir (145 baris)** → untuk menguji model

Kenapa tidak diacak? Karena ini data time series — urutan waktu penting.
Kita tidak boleh "bocorkan" data masa depan ke proses pelatihan.

---

## TAHAP 3 — Melatih Model (Notebook 03)

Kita coba 3 algoritma berbeda dan bandingkan hasilnya.

### Model 1: Pohon Keputusan (Decision Tree)

Cara kerjanya seperti flowchart — model bikin serangkaian pertanyaan:
"Apakah RSI > 0.6? Kalau iya, apakah MA7 > MA21? ..."
sampai akhirnya sampai ke kesimpulan NAIK atau TURUN.

Kita batasi kedalamannya di 5 level supaya tidak terlalu kompleks dan overfitting.

**Hasil: Akurasi 53%**

### Model 2: Random Forest

Ini versi lebih canggih dari Pohon Keputusan.
Alih-alih satu pohon, kita bikin **100 pohon sekaligus**, masing-masing dengan variasi berbeda.
Prediksi akhirnya diambil dari voting mayoritas 100 pohon itu.

Hasilnya lebih stabil karena tidak bergantung pada satu pohon saja.

**Hasil: Akurasi 61%** ← model terbaik

### Model 3: Regresi Logistik

Model yang lebih sederhana dan matematis — dia mencari garis pemisah terbaik
antara data yang NAIK dan TURUN di ruang multidimensi.

**Hasil: Akurasi 54%**

---

## TAHAP 4 — Evaluasi Hasil (Notebook 04)

Ini hasil lengkapnya:

| Model | Akurasi | Presisi | Recall | F1-Score |
|---|---|---|---|---|
| Pohon Keputusan | 0.5310 | 0.5238 | 0.1594 | 0.2444 |
| Random Forest | **0.6138** | **0.5844** | **0.6522** | **0.6164** |
| Regresi Logistik | 0.5448 | 0.5122 | 0.9130 | 0.6562 |

### Apa artinya angka-angka ini?

- **Akurasi** → dari semua prediksi, berapa persen yang benar
- **Presisi** → dari semua yang diprediksi NAIK, berapa persen yang beneran NAIK
- **Recall** → dari semua yang beneran NAIK, berapa persen yang berhasil terdeteksi
- **F1-Score** → rata-rata harmonis presisi dan recall (makin tinggi makin seimbang)

### Kenapa Random Forest menang?

Pohon Keputusan terlalu fokus ke kelas TURUN (recall NAIK cuma 16%) — artinya
dia hampir selalu tebak TURUN dan jarang berani bilang NAIK.

Regresi Logistik kebalikannya — recall NAIK-nya 91% tapi presisinya rendah,
artinya dia terlalu sering bilang NAIK padahal kenyataannya TURUN.

Random Forest paling seimbang di semua metrik — tidak terlalu condong ke salah satu kelas.

### Kepentingan Fitur (dari Random Forest)

Fitur yang paling berpengaruh terhadap prediksi:
1. `imbal_hasil_harian` — pergerakan harga dalam satu candle paling informatif
2. `rentang_harga` — volatilitas jam itu juga sangat berpengaruh
3. `rsi_14` — kondisi overbought/oversold ikut berkontribusi
4. `ma_7` dan `ma_21` — tren jangka pendek dan menengah
5. `perubahan_volume` — kontribusinya paling kecil

---

## Kesimpulan

Dari project ini kita berhasil membangun sistem prediksi arah harga BTC
menggunakan data historis OHLCV 1 jam selama Maret 2026.

**Model terbaik adalah Random Forest dengan akurasi 61%.**

Untuk konteks prediksi harga cryptocurrency yang sangat volatile dan dipengaruhi
banyak faktor eksternal (berita, regulasi, sentimen pasar), akurasi 61% itu
sudah cukup baik sebagai baseline — jauh di atas tebak-tebakan acak yang hanya 50%.

Kalau mau ditingkatkan ke depannya bisa dengan:
- Menambah periode data (lebih dari 1 bulan)
- Menambah fitur seperti data sentimen berita atau data on-chain
- Mencoba model yang lebih kompleks seperti LSTM atau XGBoost

---

*Laporan ini dibuat sebagai penjelasan lengkap alur project Data Mining BTC OHLCV*
