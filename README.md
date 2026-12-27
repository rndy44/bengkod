# UAS Bengkel Koding Data Science — Prediksi Keinginan Pindah Kerja

Dashboard **Streamlit** dan notebook analisis lengkap untuk memprediksi keinginan pindah kerja peserta pelatihan (`ingin_pindah_kerja`) berdasarkan dataset `UAS_DS_BENGKOD.csv`.

## Struktur File Utama
- `UAS_BENGKOD_RAN.ipynb` — Notebook utama (EDA lengkap, Direct Modeling baseline, Preprocessing anti-leakage, Hyperparameter Tuning + optimasi threshold CV, perbandingan 9 model, Feature Importance, dan ekspor model)
- `app.py` — Aplikasi web Streamlit interaktif (Overview & EDA, Performa & Tabel Model, Simulasi Prediksi Peserta, dan Prediksi Batch CSV)
- `requirements.txt` — Daftar dependency untuk lokal dan Streamlit Community Cloud
- `.streamlit/config.toml` — Konfigurasi tema dan server Streamlit
- `UAS_DS_BENGKOD.csv` — Dataset pelatihan (25.000 baris unik, 27 kolom awal)

## Ringkasan Perbaikan Utama
1. Pembersihan placeholder lengkap (`'-'`, `'?'`, `'tidak diisi'`, dll.) dan anomali (`'oct-49' -> '10-49'`, skala `indeks_pembangunan_kota`, dan nilai di luar rentang logis).
2. Penghapusan `1.588` baris duplikat sebelum split dan penghapusan fitur *leakage* (`sudah_ajukan_resign`) serta kolom ber-kardinalitas ekstrem (`kode_departemen_asal`).
3. Pelestarian sinyal *missingness* kategori dengan imputasi `'tidak_diketahui'` (bukan modus) serta optimasi *decision threshold* berbasis *Out-of-Fold Cross-Validation*.

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud dari GitHub
1. Buka https://share.streamlit.io dan login dengan akun GitHub Anda.
2. Klik **New app** / **Create app**.
3. Pilih:
   - **Repository:** `rndy44/bengkod`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Klik **Deploy!** (setiap kali ada `git push` ke `main`, Streamlit Cloud akan otomatis memperbarui aplikasi).
