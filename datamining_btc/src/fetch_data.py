"""
fetch_data.py
Menggabungkan semua file CSV harian dari folder data/ menjadi satu file CSV mentah.
Data sudah tersedia secara lokal, tidak perlu mengambil dari API.
"""

import pandas as pd
import glob
import os

# Lokasi folder data mentah (31 file CSV harian)
lokasi_data_mentah = os.path.join(os.path.dirname(__file__), '..', '..', 'data')

# Lokasi file output hasil penggabungan
lokasi_output = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'btc_ohlcv_raw.csv')

# Nama kolom sesuai format Binance
nama_kolom = [
    'waktu_buka', 'harga_buka', 'harga_tertinggi', 'harga_terendah', 'harga_tutup', 'volume',
    'waktu_tutup', 'volume_quote', 'jumlah_transaksi', 'volume_beli_taker',
    'volume_quote_beli_taker', 'abaikan'
]


def gabungkan_data():
    # Cari semua file CSV harian Maret 2026
    daftar_file = sorted(glob.glob(os.path.join(lokasi_data_mentah, 'BTCUSDT-1h-2026-03-*.csv')))

    if not daftar_file:
        raise FileNotFoundError(f"Tidak ada file CSV ditemukan di: {lokasi_data_mentah}")

    # Baca dan gabungkan semua file
    daftar_df = []
    for berkas in daftar_file:
        df = pd.read_csv(berkas, header=0, names=nama_kolom)
        daftar_df.append(df)

    # Gabungkan semua dataframe
    df_gabungan = pd.concat(daftar_df, ignore_index=True)

    # Hapus duplikat dan urutkan berdasarkan waktu
    df_gabungan = (df_gabungan
                   .drop_duplicates(subset='waktu_buka')
                   .sort_values('waktu_buka')
                   .reset_index(drop=True))

    # Simpan hanya kolom yang dibutuhkan
    df_hasil = df_gabungan[['waktu_buka', 'harga_buka', 'harga_tertinggi',
                             'harga_terendah', 'harga_tutup', 'volume']]
    df_hasil.to_csv(lokasi_output, index=False)

    print(f"✅ Data berhasil digabung: {len(df_hasil)} baris")
    print(f"📁 Disimpan ke: {lokasi_output}")
    return df_hasil


if __name__ == '__main__':
    gabungkan_data()
