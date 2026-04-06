"""
preprocessing.py
Melakukan pembersihan data, rekayasa fitur, normalisasi, dan pembagian data latih/uji.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import ta
import os

# Lokasi file input dan output
lokasi_input  = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'btc_ohlcv_raw.csv')
lokasi_output = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'btc_ohlcv_clean.csv')
lokasi_scaler = os.path.join(os.path.dirname(__file__), '..', 'output', 'models', 'scaler.pkl')

# Daftar nama fitur yang akan digunakan untuk pelatihan model
daftar_fitur = ['imbal_hasil_harian', 'rentang_harga', 'ma_7', 'ma_21', 'rsi_14', 'perubahan_volume']


def muat_data():
    """Membaca file CSV mentah ke dalam dataframe."""
    df = pd.read_csv(lokasi_input)
    return df


def bersihkan_data(df):
    """Membersihkan data: konversi tipe, hapus nilai kosong dan duplikat."""
    # Konversi timestamp ke format datetime
    df['waktu_buka'] = pd.to_datetime(df['waktu_buka'], unit='ms')

    # Konversi kolom harga dan volume ke tipe angka
    for kolom in ['harga_buka', 'harga_tertinggi', 'harga_terendah', 'harga_tutup', 'volume']:
        df[kolom] = pd.to_numeric(df[kolom], errors='coerce')

    print(f"Nilai kosong sebelum pembersihan:\n{df.isnull().sum()}")

    # Hapus baris dengan nilai kosong dan duplikat
    df = df.dropna()
    df = df.drop_duplicates(subset='waktu_buka')
    df = df.sort_values('waktu_buka').reset_index(drop=True)

    print(f"✅ Setelah pembersihan: {len(df)} baris")
    return df


def cek_outlier(df):
    """Mendeteksi outlier menggunakan metode IQR."""
    for kolom in ['harga_buka', 'harga_tertinggi', 'harga_terendah', 'harga_tutup', 'volume']:
        q1 = df[kolom].quantile(0.25)
        q3 = df[kolom].quantile(0.75)
        iqr = q3 - q1
        data_outlier = df[(df[kolom] < q1 - 1.5 * iqr) | (df[kolom] > q3 + 1.5 * iqr)]
        print(f"Outlier di kolom '{kolom}': {len(data_outlier)} baris")


def tambah_fitur(df):
    """Menambahkan fitur-fitur baru hasil rekayasa fitur."""
    # Imbal hasil harian: persentase perubahan harga dari buka ke tutup
    df['imbal_hasil_harian'] = (df['harga_tutup'] - df['harga_buka']) / df['harga_buka'] * 100

    # Rentang harga: selisih harga tertinggi dan terendah (ukuran volatilitas)
    df['rentang_harga'] = df['harga_tertinggi'] - df['harga_terendah']

    # Moving Average 7 dan 21 periode (indikator tren)
    df['ma_7']  = df['harga_tutup'].rolling(window=7).mean()
    df['ma_21'] = df['harga_tutup'].rolling(window=21).mean()

    # RSI 14 periode (indikator momentum overbought/oversold)
    df['rsi_14'] = ta.momentum.RSIIndicator(close=df['harga_tutup'], window=14).rsi()

    # Perubahan volume dari candle sebelumnya (dalam persen)
    df['perubahan_volume'] = df['volume'].pct_change() * 100

    # Label target: 1 jika harga tutup jam berikutnya lebih tinggi, 0 jika tidak
    df['label'] = (df['harga_tutup'].shift(-1) > df['harga_tutup']).astype(int)

    # Hapus baris yang mengandung nilai kosong akibat rolling/shift
    df = df.dropna().reset_index(drop=True)

    print(f"✅ Setelah rekayasa fitur: {len(df)} baris")
    print(f"Distribusi label:\n{df['label'].value_counts()}")
    return df


def normalisasi_dan_bagi(df):
    """Menormalisasi fitur dan membagi data menjadi data latih dan data uji."""
    # Normalisasi menggunakan MinMaxScaler (semua nilai jadi 0-1)
    skaler = MinMaxScaler()
    df[daftar_fitur] = skaler.fit_transform(df[daftar_fitur])

    # Simpan skaler untuk digunakan saat prediksi data baru
    joblib.dump(skaler, lokasi_scaler)
    print(f"✅ Skaler disimpan ke: {lokasi_scaler}")

    # Bagi data 80% latih dan 20% uji — TANPA acak karena data time series
    indeks_bagi = int(len(df) * 0.8)
    data_latih = df.iloc[:indeks_bagi]
    data_uji   = df.iloc[indeks_bagi:]

    print(f"Data latih: {len(data_latih)} baris | Data uji: {len(data_uji)} baris")
    return data_latih, data_uji, df


def jalankan():
    """Menjalankan seluruh pipeline preprocessing dari awal sampai akhir."""
    df = muat_data()
    df = bersihkan_data(df)
    cek_outlier(df)
    df = tambah_fitur(df)
    data_latih, data_uji, df_lengkap = normalisasi_dan_bagi(df)

    # Simpan data bersih ke file
    df_lengkap.to_csv(lokasi_output, index=False)
    print(f"✅ Data bersih disimpan ke: {lokasi_output}")
    return data_latih, data_uji, df_lengkap


if __name__ == '__main__':
    jalankan()
