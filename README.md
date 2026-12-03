# 🌱 EcoScan – AI-Based Waste Detection

**EcoScan** adalah aplikasi berbasis Artificial Intelligence (AI) yang dirancang untuk membantu pengguna mengenali dan mengelompokkan jenis sampah melalui gambar. Aplikasi ini memanfaatkan teknologi Deep Learning untuk mendeteksi sampah secara otomatis serta memberikan informasi dan saran pengolahan sampah sebagai upaya meningkatkan kesadaran terhadap pengelolaan lingkungan.

## ✨ Fitur Utama

- **AI Waste Detection** – Mendeteksi jenis sampah berdasarkan gambar yang diunggah pengguna.
- **14 Waste Categories** – Mengidentifikasi sampah ke dalam 14 kategori berdasarkan model AI.
- **Confidence Score** – Menampilkan tingkat keyakinan hasil prediksi AI.
- **Waste Processing Recommendations** – Memberikan rekomendasi pemanfaatan kembali sampah menjadi barang yang berguna.
- **Detection History** – Menyimpan riwayat hasil deteksi ke dalam database MySQL.
- **Educational Information** – Menyediakan informasi edukatif mengenai jenis dan pengelolaan sampah.

## 🗑️ Kategori Sampah

EcoScan menggunakan model AI dengan 14 kategori sampah:

1. Botol Plastik
2. Gelas Plastik
3. Kemasan Sachet
4. Kotak Makanan Plastik
5. Kardus dan Kertas
6. Kaleng
7. Botol Kaca
8. Sampah Organik
9. Sampah Plastik
10. Puntung Rokok
11. Sampah Residu
12. Baterai Bekas
13. Sampah Elektronik
14. Aluminium

## 🛠️ Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| Flask | Framework pengembangan web |
| TensorFlow / Keras | Pengembangan dan pemrosesan model AI |
| NumPy | Pengolahan data numerik |
| Pillow (PIL) | Pemrosesan gambar |
| MySQL | Penyimpanan riwayat deteksi |
| HTML, CSS, JavaScript | Pengembangan antarmuka website |
| Laragon | Lingkungan database lokal |

## 📂 Struktur Project

```text
EcoScan/
│
├── app.py
├── README.md
├── .gitignore
│
├── model/
│   ├── ecoscan_model_14kelas_uji.keras
│   └── class_names_14kelas_uji.json
│
├── static/
│   ├── css/
│   ├── js/
│   ├── images/
│   └── uploads/
│
├── templates/
│   ├── index.html
│   ├── kategori.html
│   ├── edukasi.html
│   ├── cara_kerja.html
│   ├── deteksi.html
│   ├── hasil.html
│   └── pengolahan.html
│
└── venv/
```

## ⚙️ Instalasi dan Menjalankan Aplikasi

### 1. Clone Repository

```bash
git clone https://github.com/lutvivianirosyidah/EcoScan.git
```

### 2. Masuk ke Folder Project

```bash
cd EcoScan
```

### 3. Buat Virtual Environment

```bash
python -m venv venv
```

Aktifkan virtual environment di Windows:

```bash
venv\Scripts\activate
```

### 4. Instal Library

```bash
pip install flask tensorflow numpy pillow mysql-connector-python
```

### 5. Konfigurasi Database

Pastikan MySQL sudah berjalan melalui Laragon.

Buat database dengan nama:

```sql
CREATE DATABASE db_ecoscan;
```

Pastikan tabel `riwayat_deteksi` tersedia dengan kolom yang sesuai:

- `nama_file`
- `kategori`
- `skor_prediksi`
- `waktu_deteksi` (jika digunakan oleh tabel riwayat)

Sesuaikan konfigurasi koneksi MySQL pada `app.py` dengan pengaturan database lokal.

### 6. Jalankan Aplikasi

```bash
python app.py
```

Buka browser dan akses:

```text
http://127.0.0.1:5000
```

## 🤖 Model Artificial Intelligence

EcoScan menggunakan model Deep Learning berbasis TensorFlow/Keras untuk melakukan klasifikasi gambar sampah ke dalam 14 kategori.

Model menghasilkan prediksi kategori beserta confidence score. Sistem menggunakan batas confidence sebesar 60% untuk menentukan apakah hasil deteksi dapat dikenali.

## 🌍 Tujuan Pengembangan

EcoScan dikembangkan untuk mendukung peningkatan kesadaran masyarakat terhadap pemilahan dan pengelolaan sampah melalui pemanfaatan teknologi Artificial Intelligence.

Dengan adanya EcoScan, diharapkan pengguna dapat lebih mudah mengenali jenis sampah dan memperoleh inspirasi untuk mengolah kembali sampah menjadi sesuatu yang bermanfaat.

---

**EcoScan – Smart Waste Detection for a Cleaner Environment 🌱**
