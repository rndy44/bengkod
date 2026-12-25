# UAS Bengkel Koding Data Science — Prediksi Keinginan Pindah Kerja

Dashboard **Streamlit** dan notebook analisis untuk memprediksi keinginan pindah kerja peserta pelatihan berdasarkan dataset `UAS_DS_BENGKOD.csv`.

## Struktur File Utama
- `app.py` — Aplikasi web Streamlit (Overview & EDA, Performa & Tabel Model, Prediksi Peserta, dan Prediksi Batch CSV)
- `requirements.txt` — Daftar dependency untuk lokal dan Streamlit Community Cloud
- `.streamlit/config.toml` — Konfigurasi tema dan server Streamlit
- `UAS_BENGKOD.ipynb` — Notebook EDA, Direct Modeling, Preprocessing, Hyperparameter Tuning, dan tabel analisis lengkap
- `UAS_DS_BENGKOD.csv` — Dataset pelatihan (25.000 baris, 27 kolom)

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
4. Klik **Deploy!** dan tunggu proses instalasi selesai (~1–2 menit).
