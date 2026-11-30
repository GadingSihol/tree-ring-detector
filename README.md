# 🌲 Tree Ring Detector & Age Estimator

Aplikasi berbasis **Streamlit** dan **Computer Vision** untuk mendeteksi serta menghitung jumlah lingkaran tahun (*tree rings*) pada penampang batang pohon guna mengestimasi usia pohon secara otomatis.

🌐 **Live Demo:** [Buka Aplikasi Tree Ring Detector](https://tree-ring-detector.streamlit.app/)

---

## Anggota Kelompok

| Nama | NIM |
| --- | --- |
| Sherly Tamara | 535250068 |
| Josephine Asnat | 535250072 |
| Calvin Emanuel Suhendra | 535250080 |
| Gading Sihol Yobel Simanjuntak | 535250084 |

---

## ✨ Fitur Utama

- **Informasi Dataset.** Validasi arsip ZIP lokal dan tampilkan ringkasan jumlah gambar serta anotasi.
- **Deteksi Cincin dan Estimasi Usia.** Tingkatkan kontras dengan gabungan kanal L* CIELAB dan kanal biru, bilateral filtering, CLAHE, serta unsharp masking. Segmentasi penampang menggunakan HSV atau rembg jika tersedia. Pusat kayu (*pith*) dicari dengan distance transform dan gradien Sobel. Kontur cincin dilacak pada koordinat polar dengan dynamic programming dan dapat diperhalus dengan Canny serta filter morfologi.
- **Training / Calibration.** Kalibrasi parameter deteksi pada citra asli UruDendro4 dengan anotasi valid, simpan parameter terbaik, dan unduh riwayat kalibrasi dalam CSV.
- **Testing / Evaluation.** Uji dataset Google lokal atau unggah satu maupun beberapa gambar JPG, JPEG, PNG, atau arsip ZIP. Anotasi JSON pasangan bersifat opsional dan digunakan untuk membandingkan prediksi dengan jumlah cincin acuan. Pada dataset Google lokal, aplikasi membandingkan konfigurasi tanpa Canny dan filter morfologi, konfigurasi bawaan, serta konfigurasi terkalibrasi. Pengujian membutuhkan parameter kalibrasi tersimpan.
- **Eksperimen CCL.** Kalibrasi ambang *Connected Component Labeling* menggunakan UruDendro4, lalu bandingkan deteksi dengan dan tanpa penyaringan CCL pada dataset Google.
- **Visualisasi dan Ekspor.** Lihat perbandingan akurasi, tabel evaluasi, dan panel gambar hasil deteksi. Unduh ringkasan, detail, serta perbandingan metode dalam format CSV.

---

## 📦 Sumber & Unduh Dataset
Karena ukuran dataset melebihi batas ukuran file repositori GitHub (100 MB), file dataset disimpan secara terpisah. Anda dapat mengakses sumber dataset asli maupun mengunduh paket `.ZIP` siap pakai melalui tautan berikut:

- **Sumber Dataset Asli (Zenodo):** [Zenodo Record #15653340](https://zenodo.org/records/15653340)
- **Dataset Proyek Siap Pakai (Google Drive):** [Download Dataset_Tree Rings.zip](http://drive.google.com/drive/folders/1ImW1HAowRYFyEkHqa8R9DdDRrtXSG-IE)

Setelah mengunduh `Dataset_Tree Rings.zip` dari Google Drive, letakkan file tersebut ke dalam folder `Streamlit/dataset/` untuk deteksi otomatis di mode lokal, atau unggah langsung melalui menu **Dataset Proyek (.ZIP)** di antarmuka aplikasi.

---

## 📁 Struktur Proyek

```text
Tree_Rings/
├── .streamlit/
│   └── config.toml
├── results/
├── Streamlit/
│   └── dataset/
│       └── dataset_tree_rings_fix.zip
├── .gitignore
├── README.md
├── app.py
├── detector.py
├── requirements.txt
├── research.py
└── train.py
```

Folder `Streamlit/dataset/` digunakan untuk menyimpan ZIP yang diunduh terpisah saat menjalankan aplikasi secara lokal.

---

## Cara Menjalankan di Perangkat Sendiri (Lokal)

Buka folder proyek di VS Code, lalu buka terminal di folder yang berisi `app.py` dan `requirements.txt`. Gunakan Python 3.12. Dataset ZIP opsional jika Anda hanya ingin mencoba unggah gambar.

### Windows PowerShell dengan virtual environment

Jika belum punya virtual environment, buat dengan perintah berikut.

```powershell
py -3.12 -m venv venv
```

Jika perintah `py` tidak tersedia, cek `python --version`. Jika menunjuk ke Python 3.12, gunakan `python -m venv venv`.

Instal dependensi dan jalankan Streamlit melalui Python di dalam `venv`.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

Perintah ini bisa digunakan saat PowerShell memblokir skrip aktivasi `Activate.ps1` dan eksekusi `python.exe` di dalam `venv` diizinkan.

### Windows dengan Python yang sudah terpasang

Jika `venv\Scripts\python.exe` diblokir tetapi Python 3.12 yang terpasang di Windows diizinkan berjalan, gunakan interpreter tersebut. Dependensi diinstal untuk akun pengguna Anda dan dapat dipakai bersama proyek Python lain pada versi yang sama.

```powershell
py -3.12 -m pip install --user -r requirements.txt
py -3.12 -m streamlit run app.py
```

Jika `py` tidak tersedia dan `python --version` menunjukkan Python 3.12, gunakan `python` sebagai pengganti `py -3.12` pada kedua perintah. Jika Python yang terpasang juga diblokir oleh kebijakan perangkat, gunakan demo online di bagian berikut atau minta bantuan administrator perangkat.

### macOS atau Linux

```bash
python3.12 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
./venv/bin/python -m streamlit run app.py
```

Buka **Local URL** yang ditampilkan di terminal, biasanya `http://localhost:8501`. Tekan `Ctrl+C` di terminal untuk menghentikan aplikasi.

---

## 🌐 Cara Lain untuk Mengetes Aplikasi
### Akses Online Langsung (Tanpa Instalasi)
Buka tautan aplikasi yang sudah di-*deploy* di **[tree-ring-detector.streamlit.app](https://tree-ring-detector.streamlit.app/)** melalui browser HP atau laptop untuk langsung menguji deteksi lingkaran pohon secara online.
