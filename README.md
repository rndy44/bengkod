# UAS Bengkel Koding Data Science — Prediksi Keinginan Pindah Kerja

Dashboard **Streamlit** dan notebook analisis lengkap untuk memprediksi keinginan pindah kerja peserta pelatihan (`ingin_pindah_kerja`) berdasarkan dataset `UAS_DS_BENGKOD.csv`.

## Struktur File Utama
- `UAS_BENGKOD_RAN.ipynb` — Notebook utama (EDA, Direct Modeling baseline, Preprocessing ketat anti-leakage, Hyperparameter Tuning + optimasi threshold CV, perbandingan 9 model, Feature Importance, dan ekspor model)
- `app.py` — Aplikasi web Streamlit interaktif (Overview & EDA, Performa & Tabel Model, Simulasi Prediksi Peserta, dan Prediksi Batch CSV)
- `requirements.txt` — Daftar dependency untuk lokal dan Streamlit Community Cloud
- `.streamlit/config.toml` — Konfigurasi tema dan server Streamlit
- `UAS_DS_BENGKOD.csv` — Dataset resmi UAS (25.000 baris unik ID, 27 kolom)

## Ringkasan Penanganan Anti-Leakage & Benchmark Realistis (`F1 0.60–0.69`)
1. Menghapus `1.588` duplikat penuh serta `5.903` *near-duplicate* profil inti peserta sebelum `train_test_split` agar tidak terjadi kontaminasi antara data latih dan uji (menyisakan `19.096` profil unik).
2. Menghapus fitur ID (`id_peserta`, `kode_departemen_asal`), *leakage* langsung (`sudah_ajukan_resign`), dan *post-outcome proxy leakage* (`akses_lamaran_linkedin`, `skor_kepuasan_kerja`, `persentase_kenaikan_gaji`, `estimasi_gaji_bulanan_juta`).
3. Pembersihan placeholder lengkap (`'-'`, `'?'`, `'tidak diisi'`), koreksi `'oct-49' -> '10-49'`, skala `indeks_pembangunan_kota`, imputasi `'tidak_diketahui'`, serta optimasi *decision threshold*.

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud dari GitHub
1. Buka https://share.streamlit.io dan login dengan akun GitHub Anda.
2. Pilih **Repository:** `rndy44/bengkod`, **Branch:** `main`, **Main file path:** `app.py`.
3. Setiap pembaruan yang di-push ke branch `main` otomatis memperbarui aplikasi Streamlit.
