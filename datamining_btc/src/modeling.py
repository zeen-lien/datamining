"""
modeling.py
Melatih 3 model klasifikasi dan membandingkan hasil evaluasinya.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
import joblib
import os

# Lokasi file dan folder
lokasi_data     = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed', 'btc_ohlcv_clean.csv')
folder_model    = os.path.join(os.path.dirname(__file__), '..', 'output', 'models')
folder_gambar   = os.path.join(os.path.dirname(__file__), '..', 'output', 'figures')

# Nama kolom fitur dan kolom target
daftar_fitur = ['imbal_hasil_harian', 'rentang_harga', 'ma_7', 'ma_21', 'rsi_14', 'perubahan_volume']
kolom_target = 'label'


def muat_dan_bagi():
    """Memuat data bersih dan membaginya menjadi data latih dan data uji."""
    df = pd.read_csv(lokasi_data)

    # Bagi 80% latih, 20% uji — urutan waktu dijaga
    indeks_bagi = int(len(df) * 0.8)
    data_latih = df.iloc[:indeks_bagi]
    data_uji   = df.iloc[indeks_bagi:]

    fitur_latih  = data_latih[daftar_fitur]
    target_latih = data_latih[kolom_target]
    fitur_uji    = data_uji[daftar_fitur]
    target_uji   = data_uji[kolom_target]

    return fitur_latih, target_latih, fitur_uji, target_uji, df


def latih_model(fitur_latih, target_latih):
    """Melatih ketiga model klasifikasi dan menyimpannya ke file."""
    daftar_model = {
        'Pohon Keputusan':    DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest':      RandomForestClassifier(n_estimators=100, random_state=42),
        'Regresi Logistik':   LogisticRegression(max_iter=1000, random_state=42),
    }

    model_terlatih = {}
    for nama, model in daftar_model.items():
        # Latih model
        model.fit(fitur_latih, target_latih)
        model_terlatih[nama] = model

        # Simpan model ke file
        nama_file = nama.lower().replace(' ', '_') + '.pkl'
        joblib.dump(model, os.path.join(folder_model, nama_file))
        print(f"✅ {nama} selesai dilatih dan disimpan")

    return model_terlatih


def evaluasi(model_terlatih, fitur_uji, target_uji):
    """Mengevaluasi setiap model dan menampilkan laporan klasifikasi."""
    hasil_evaluasi = {}

    for nama, model in model_terlatih.items():
        prediksi = model.predict(fitur_uji)

        hasil_evaluasi[nama] = {
            'akurasi':   accuracy_score(target_uji, prediksi),
            'presisi':   precision_score(target_uji, prediksi, zero_division=0),
            'recall':    recall_score(target_uji, prediksi, zero_division=0),
            'f1':        f1_score(target_uji, prediksi, zero_division=0),
            'matriks_konfusi': confusion_matrix(target_uji, prediksi),
            'prediksi':  prediksi,
        }

        print(f"\n--- {nama} ---")
        print(classification_report(target_uji, prediksi, target_names=['TURUN', 'NAIK']))

    return hasil_evaluasi


def buat_semua_visualisasi(hasil_evaluasi, model_terlatih, df, target_uji):
    """Membuat dan menyimpan semua grafik visualisasi."""
    os.makedirs(folder_gambar, exist_ok=True)

    # 1. Grafik garis harga BTC historis
    gambar, sumbu = plt.subplots(figsize=(14, 4))
    sumbu.plot(df['harga_tutup'].values, color='steelblue', linewidth=0.8)
    sumbu.set_title('Harga BTC/USDT - Maret 2026 (1 Jam)')
    sumbu.set_xlabel('Candle ke-')
    sumbu.set_ylabel('Harga (USDT)')
    plt.tight_layout()
    plt.savefig(os.path.join(folder_gambar, '1_harga_btc.png'), dpi=150)
    plt.close()

    # 2. Grafik batang distribusi label NAIK vs TURUN
    gambar, sumbu = plt.subplots(figsize=(5, 4))
    df['label'].value_counts().rename({0: 'TURUN', 1: 'NAIK'}).plot(
        kind='bar', ax=sumbu, color=['tomato', 'seagreen'])
    sumbu.set_title('Distribusi Label NAIK vs TURUN')
    sumbu.set_xlabel('Label')
    sumbu.set_ylabel('Jumlah')
    plt.tight_layout()
    plt.savefig(os.path.join(folder_gambar, '2_distribusi_label.png'), dpi=150)
    plt.close()

    # 3. Heatmap matriks korelasi antar fitur
    gambar, sumbu = plt.subplots(figsize=(8, 6))
    korelasi = df[daftar_fitur + [kolom_target]].corr()
    sns.heatmap(korelasi, annot=True, fmt='.2f', cmap='coolwarm', ax=sumbu)
    sumbu.set_title('Matriks Korelasi')
    plt.tight_layout()
    plt.savefig(os.path.join(folder_gambar, '3_matriks_korelasi.png'), dpi=150)
    plt.close()

    # 4. Matriks konfusi untuk setiap model
    for nama, hasil in hasil_evaluasi.items():
        gambar, sumbu = plt.subplots(figsize=(4, 3))
        sns.heatmap(hasil['matriks_konfusi'], annot=True, fmt='d', cmap='Blues',
                    xticklabels=['TURUN', 'NAIK'], yticklabels=['TURUN', 'NAIK'], ax=sumbu)
        sumbu.set_title(f'Matriks Konfusi - {nama}')
        sumbu.set_xlabel('Prediksi')
        sumbu.set_ylabel('Aktual')
        plt.tight_layout()
        nama_file = f"4_konfusi_{nama.lower().replace(' ', '_')}.png"
        plt.savefig(os.path.join(folder_gambar, nama_file), dpi=150)
        plt.close()

    # 5. Grafik batang perbandingan akurasi ketiga model
    nama_model = list(hasil_evaluasi.keys())
    nilai_akurasi = [hasil_evaluasi[n]['akurasi'] for n in nama_model]

    gambar, sumbu = plt.subplots(figsize=(6, 4))
    batang = sumbu.bar(nama_model, nilai_akurasi, color=['steelblue', 'seagreen', 'tomato'])
    sumbu.set_ylim(0, 1)
    sumbu.set_title('Perbandingan Akurasi 3 Model')
    sumbu.set_ylabel('Akurasi')
    for b, akurasi in zip(batang, nilai_akurasi):
        sumbu.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                   f'{akurasi:.3f}', ha='center', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(folder_gambar, '5_perbandingan_akurasi.png'), dpi=150)
    plt.close()

    # 6. Tingkat kepentingan fitur dari Random Forest
    rf = model_terlatih['Random Forest']
    kepentingan_fitur = pd.Series(rf.feature_importances_, index=daftar_fitur).sort_values(ascending=True)

    gambar, sumbu = plt.subplots(figsize=(6, 4))
    kepentingan_fitur.plot(kind='barh', ax=sumbu, color='steelblue')
    sumbu.set_title('Kepentingan Fitur - Random Forest')
    plt.tight_layout()
    plt.savefig(os.path.join(folder_gambar, '6_kepentingan_fitur.png'), dpi=150)
    plt.close()

    # 7. Perbandingan nilai aktual vs prediksi (50 data terakhir, pakai Random Forest)
    prediksi_rf = hasil_evaluasi['Random Forest']['prediksi']
    jumlah_tampil = 50
    nilai_aktual   = list(target_uji)[-jumlah_tampil:]
    nilai_prediksi = list(prediksi_rf)[-jumlah_tampil:]

    gambar, sumbu = plt.subplots(figsize=(12, 4))
    sumbu.plot(nilai_aktual,   label='Aktual',              marker='o', markersize=3, linewidth=1)
    sumbu.plot(nilai_prediksi, label='Prediksi (RF)',       marker='x', markersize=3, linewidth=1, linestyle='--')
    sumbu.set_title('Aktual vs Prediksi - 50 Data Terakhir (Random Forest)')
    sumbu.set_ylabel('Label (0=TURUN, 1=NAIK)')
    sumbu.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder_gambar, '7_aktual_vs_prediksi.png'), dpi=150)
    plt.close()

    print(f"\n✅ Semua visualisasi disimpan ke: {folder_gambar}")


def jalankan():
    """Menjalankan seluruh pipeline pelatihan dan evaluasi model."""
    fitur_latih, target_latih, fitur_uji, target_uji, df = muat_dan_bagi()
    model_terlatih = latih_model(fitur_latih, target_latih)
    hasil_evaluasi = evaluasi(model_terlatih, fitur_uji, target_uji)
    buat_semua_visualisasi(hasil_evaluasi, model_terlatih, df, target_uji)
    return hasil_evaluasi


if __name__ == '__main__':
    jalankan()
