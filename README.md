# Aplikasi Prediksi Penyewaan Sepeda Seoul

Isi folder (taruh semua dalam satu folder):
- app.py, fitur.py, requirements.txt (dari paket ini)
- model_terbaik.joblib, kolom_fitur.json, seoul_bike_siap_model.csv (diunduh dari cell D3 di notebook)

## Menjalankan di komputer
    pip install -r requirements.txt
    streamlit run app.py

## Deploy gratis (Streamlit Community Cloud)
1. Upload semua file di atas ke repository GitHub.
2. Buka share.streamlit.io, login dengan GitHub, pilih repository, file utama: app.py.
3. Kalau muncul error versi scikit-learn, isi requirements.txt dengan versi yang dicetak cell D1
   (contoh: scikit-learn==1.6.1). Aplikasi juga otomatis melatih ulang dari CSV kalau model gagal dimuat.
