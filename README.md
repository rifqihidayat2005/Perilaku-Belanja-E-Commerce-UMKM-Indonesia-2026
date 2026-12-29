# Dashboard Streamlit – Perilaku Konsumen E-Commerce UMKM Indonesia 2026

Aplikasi Streamlit untuk menganalisis dataset Kaggle:

https://www.kaggle.com/datasets/luthfimuthathohirin/indonesia-umkm-ecommerce-consumer-behavior-2026

Dataset diambil langsung menggunakan `kagglehub`. Pengguna tidak perlu mengunggah CSV secara manual.

## Fitur

1. Beranda dan ringkasan dataset.
2. Pemeriksaan data, tipe variabel, missing value, dan duplikasi.
3. Statistik deskriptif A1–A8.
4. Statistik inferensial B1–B5: Pearson, Welch t-test, ANOVA, Chi-Square, dan interval kepercayaan 95%.
5. Tiga insight otomatis berdasarkan data.
6. Machine Learning: Random Forest, HistGradientBoosting, dan Hybrid Ensemble.
7. Unduh data hasil pembersihan sebagai CSV.

## Cara menjalankan di Windows

1. Ekstrak ZIP aplikasi.
2. Buka folder `Analisis_UMKM_Streamlit`.
3. Klik area alamat folder, ketik `cmd`, lalu tekan Enter.
4. Jalankan perintah berikut satu per satu:

```bat
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

5. Browser akan terbuka. Bila tidak terbuka otomatis, akses alamat yang muncul di terminal, biasanya `http://localhost:8501`.
6. Klik **Ambil / Muat Ulang Dataset** pada sidebar.

## Catatan akses Kaggle

Aplikasi membutuhkan koneksi internet untuk mengunduh dataset. Jika Kaggle meminta autentikasi, buat Kaggle API Token dari pengaturan akun Kaggle dan atur kredensial Kaggle pada lingkungan tempat aplikasi dijalankan. Jangan membagikan token atau memasukkannya ke file publik.

## Catatan analisis

- File tabular pertama yang ditemukan akan dimuat otomatis. Jika dataset berisi beberapa file, pilih file yang ingin dianalisis melalui sidebar.
- Pembersihan mengikuti notebook: merapikan nama/teks kolom, mencoba mengubah kolom teks yang sebagian besar berupa angka menjadi numerik, dan menghapus baris duplikat.
- Pemilihan target Machine Learning harus diperiksa kembali sesuai tujuan penelitian. Aplikasi menyediakan pemilihan target secara manual.
- Korelasi tidak membuktikan hubungan sebab-akibat.
