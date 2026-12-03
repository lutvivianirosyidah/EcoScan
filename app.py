
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image, UnidentifiedImageError
import tensorflow as tf
import numpy as np
import mysql.connector
from mysql.connector import Error
import os
import json
import uuid

app = Flask(__name__)

# ==========================================
# 1. PENGATURAN APLIKASI
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "ecoscan_model_14kelas_uji.keras"
)

CLASS_NAMES_PATH = os.path.join(
    BASE_DIR, "model", "class_names_14kelas_uji.json"
)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

BATAS_CONFIDENCE = 60.0

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024



# ==========================================
# 2. KONEKSI DATABASE MYSQL TIDB CLOUD
# ==========================================

from dotenv import load_dotenv

load_dotenv()

DB_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "port": int(os.getenv("DB_PORT", "4000")),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME", "db_ecoscan"),
    "ssl_ca": os.path.join(BASE_DIR, "certs", "ca.pem"),
    "ssl_verify_cert": True,
    "ssl_verify_identity": True
}


def koneksi_database():
    return mysql.connector.connect(**DB_CONFIG)


def simpan_riwayat(nama_file, kategori, skor_prediksi):
    koneksi = None
    cursor = None

    try:
        koneksi = koneksi_database()
        cursor = koneksi.cursor()

        sql = """
            INSERT INTO riwayat_deteksi
            (nama_file, kategori, skor_prediksi)
            VALUES (%s, %s, %s)
        """

        cursor.execute(
            sql,
            (nama_file, kategori, skor_prediksi)
        )

        koneksi.commit()

        print("Riwayat berhasil disimpan!")
        print("Nama file:", nama_file)
        print("Kategori:", kategori)
        print("Skor:", skor_prediksi)

    except Error:
        if koneksi and koneksi.is_connected():
            koneksi.rollback()

        app.logger.exception("Gagal menyimpan riwayat TiDB")
        raise

    finally:
        if cursor:
            cursor.close()

        if koneksi and koneksi.is_connected():
            koneksi.close()


# ==========================================
# 3. MEMUAT MODEL AI
# ==========================================

model = None
class_names = []

try:
    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            "Jumlah output model tidak sesuai jumlah kategori."
        )

    print("Model AI EcoScan berhasil dimuat!")
    print("Jumlah kategori:", len(class_names))
    print("Kategori:", class_names)

except Exception as error:
    print("Model AI gagal dimuat:", error)


# ==========================================
# 4. DATA SARAN PENGOLAHAN
# ==========================================

data_saran = {
    "botol_plastik": {
        "nama": "Botol Plastik",
        "saran": [
            {
                "judul": "Pot Tanaman",
                "deskripsi": "Botol bekas dapat diubah menjadi pot tanaman.",
                "gambar": "images/pot_botol.jpg"
            },
            {
                "judul": "Kebun Vertikal",
                "deskripsi": "Botol bekas dapat dimanfaatkan sebagai wadah tanaman.",
                "gambar": "images/kebun_vertikal.jpg"
            },
            {
                "judul": "Tempat Pensil",
                "deskripsi": "Bagian bawah botol dapat digunakan sebagai tempat pensil.",
                "gambar": "images/tempat_pensil.jpg"
            },
            {
                "judul": "Hiasan Gantung Ubur-Ubur",
                "deskripsi": "Botol plastik dapat dibuat menjadi hiasan gantung.",
                "gambar": "images/ubur_ubur.jpg"
            }
        ]
    },

    "gelas_plastik": {
        "nama": "Gelas Plastik",
        "saran": [
            {
                "judul": "Pot Bibit Tanaman",
                "deskripsi": "Gelas plastik dapat digunakan untuk menyemai bibit.",
                "gambar": "images/pot_bibit_gelas.jpg"
            },
            {
                "judul": "Wadah Alat Tulis",
                "deskripsi": "Gelas plastik dapat dijadikan wadah alat tulis.",
                "gambar": "images/wadah_alat_tulis_gelas.jpg"
            },
            {
                "judul": "Hiasan Gantung",
                "deskripsi": "Gelas plastik dapat dijadikan dekorasi gantung.",
                "gambar": "images/hiasan_gantung_gelas.jpg"
            },
            {
                "judul": "Wadah Perlengkapan Kerajinan",
                "deskripsi": "Gunakan untuk menyimpan perlengkapan kerajinan.",
                "gambar": "images/wadah_kerajinan_gelas.jpg"
            }
        ]
    },

    "sachet": {
        "nama": "Kemasan Sachet",
        "saran": [
            {
                "judul": "Tas Anyaman dari Sachet",
                "deskripsi": "Kemasan sachet dapat dianyam menjadi tas.",
                "gambar": "images/tas_anyaman_sachet.jpg"
            },
            {
                "judul": "Dompet dari Sachet",
                "deskripsi": "Kemasan sachet dapat dianyam menjadi dompet.",
                "gambar": "images/dompet_sachet.jpg"
            },
            {
                "judul": "Bunga Hias dari Sachet",
                "deskripsi": "Kemasan sachet dapat dibentuk menjadi bunga.",
                "gambar": "images/bunga_sachet.jpg"
            },
            {
                "judul": "Tempat Tisu dari Sachet",
                "deskripsi": "Kemasan sachet dapat digunakan sebagai hiasan kotak tisu.",
                "gambar": "images/tempat_tisu_sachet.jpg"
            }
        ]
    },

    "kotak_makanan": {
        "nama": "Kotak Makanan Plastik",
        "saran": []
    },

    "kardus_kertas": {
        "nama": "Kardus dan Kertas",
        "saran": []
    },

    "kaleng": {
        "nama": "Kaleng",
        "saran": []
    },

    "botol_kaca": {
        "nama": "Botol Kaca",
        "saran": []
    },

    "sampah_organik": {
        "nama": "Sampah Organik",
        "saran": []
    },

    "sampah_plastik": {
        "nama": "Sampah Plastik",
        "saran": []
    },

    "puntung_rokok": {
        "nama": "Puntung Rokok",
        "saran": []
    },

    "sampah_residu": {
        "nama": "Sampah Residu",
        "saran": []
    },

    "baterai_bekas": {
        "nama": "Baterai Bekas",
        "saran": []
    },

    "sampah_elektronik": {
        "nama": "Sampah Elektronik",
        "saran": []
    },

    "aluminium": {
        "nama": "Aluminium",
        "saran": []
    }
}


# ==========================================
# 5. VALIDASI FILE
# ==========================================

def file_diizinkan(nama_file):
    return (
        "." in nama_file
        and nama_file.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ==========================================
# 6. MEMBUAT NAMA FILE PENDEK DAN UNIK
# ==========================================

def buat_nama_file_unik(nama_asli):

    _, ekstensi = os.path.splitext(nama_asli)

    ekstensi = ekstensi.lower()

    while True:

        kode_unik = uuid.uuid4().hex[:8]

        nama_file = f"img_{kode_unik}{ekstensi}"

        lokasi_file = os.path.join(
            UPLOAD_FOLDER,
            nama_file
        )

        if not os.path.exists(lokasi_file):
            return nama_file


# ==========================================
# 7. FUNGSI PREDIKSI AI
# ==========================================

def prediksi_sampah(lokasi_file):

    if model is None or not class_names:
        raise RuntimeError("Model AI belum tersedia.")

    with Image.open(lokasi_file) as gambar:

        gambar = gambar.convert("RGB")
        gambar = gambar.resize((224, 224))

        gambar_array = np.array(
            gambar,
            dtype=np.float32
        )

    gambar_array = np.expand_dims(
        gambar_array,
        axis=0
    )

    hasil_prediksi = model.predict(
        gambar_array,
        verbose=0
    )[0]

    if len(hasil_prediksi) != len(class_names):
        raise ValueError(
            "Jumlah output model tidak sesuai daftar kategori."
        )

    indeks = int(np.argmax(hasil_prediksi))

    kategori = class_names[indeks]

    confidence = round(
        float(hasil_prediksi[indeks]) * 100,
        2
    )

    if confidence < BATAS_CONFIDENCE:
        return None, confidence, False

    return kategori, confidence, True


# ==========================================
# 8. HALAMAN UTAMA
# ==========================================

@app.route("/")
def index():
    return render_template("index.html")


# ==========================================
# 9. HALAMAN KATEGORI
# ==========================================

@app.route("/kategori")
def kategori():
    return render_template("kategori.html")


# ==========================================
# 10. HALAMAN EDUKASI
# ==========================================

@app.route("/edukasi")
def edukasi():
    return render_template("edukasi.html")


# ==========================================
# 11. HALAMAN CARA KERJA
# ==========================================

@app.route("/cara-kerja")
def cara_kerja():
    return render_template("cara_kerja.html")


# ==========================================
# 12. HALAMAN DETEKSI
# ==========================================

@app.route("/deteksi")
def deteksi():
    return render_template("deteksi.html")


# ==========================================
# 13. HALAMAN SARAN PENGOLAHAN
# ==========================================

@app.route("/pengolahan")
def pengolahan():

    jenis = request.args.get(
        "kategori", ""
    ).strip()

    hasil = data_saran.get(jenis)

    if hasil is None:
        return (
            f"Saran pengolahan untuk kategori '{jenis}' "
            "belum tersedia.",
            404
        )

    return render_template(
        "pengolahan.html",
        hasil=hasil,
        jenis=jenis
    )


# ==========================================
# 14. PROSES UPLOAD DAN DETEKSI
# ==========================================

@app.route("/upload", methods=["POST"])
def upload():

    if "gambar" not in request.files:
        return "File gambar tidak ditemukan.", 400

    file = request.files["gambar"]

    if file.filename == "":
        return "Kamu belum memilih gambar.", 400

    if not file_diizinkan(file.filename):
        return "Format harus PNG, JPG, JPEG, atau WEBP.", 400

    if model is None or not class_names:
        return "Model AI belum tersedia. Periksa folder model.", 500

    # Nama asli file dari pengguna
    nama_asli = secure_filename(file.filename)

    if not nama_asli or not file_diizinkan(nama_asli):
        return "Nama file tidak valid.", 400

    # Buat nama file pendek dan unik untuk penyimpanan gambar
    nama_file = buat_nama_file_unik(nama_asli)

    lokasi_file = os.path.join(
        app.config["UPLOAD_FOLDER"],
        nama_file
    )

    # Simpan gambar ke folder uploads
    file.save(lokasi_file)

    # ======================================
    # PROSES PREDIKSI AI
    # ======================================

    try:

        kategori_prediksi, confidence, dikenali = (
            prediksi_sampah(lokasi_file)
        )

    except (UnidentifiedImageError, OSError, ValueError):

        if os.path.exists(lokasi_file):
            os.remove(lokasi_file)

        return (
            "File tidak dapat dibaca sebagai gambar. "
            "Silakan gunakan gambar lain.",
            400
        )

    except Exception:

        app.logger.exception("Prediksi AI gagal")

        if os.path.exists(lokasi_file):
            os.remove(lokasi_file)

        return (
            "Terjadi kesalahan saat memproses gambar.",
            500
        )

    # ======================================
    # MENENTUKAN KATEGORI UNTUK DATABASE
    # ======================================

    if dikenali:

        kategori_simpan = data_saran.get(
            kategori_prediksi, {}
        ).get(
            "nama",
            kategori_prediksi
        )

    else:

        kategori_simpan = "Belum Dikenali"

    # ======================================
    # SIMPAN RIWAYAT KE DATABASE MYSQL
    # ======================================

    try:

        simpan_riwayat(
            nama_file=nama_asli,
            kategori=kategori_simpan,
            skor_prediksi=confidence
        )

    except Error as e:

        app.logger.exception("Gagal menyimpan riwayat")

        if os.path.exists(lokasi_file):
            os.remove(lokasi_file)

        return (
            f"Gagal menyimpan riwayat MySQL: {str(e)}",
            500
        )

    # ======================================
    # JIKA SAMPAH BELUM DIKENALI
    # ======================================

    if not dikenali:

        return render_template(
            "hasil.html",
            nama_file=nama_file,
            nama_asli=nama_asli,
            dikenali=False,
            confidence=confidence
        )

    # ======================================
    # JIKA SAMPAH BERHASIL DIKENALI
    # ======================================

    return render_template(
        "hasil.html",
        nama_file=nama_file,
        nama_asli=nama_asli,
        kategori=kategori_prediksi,
        confidence=confidence,
        dikenali=True
    )


# ==========================================
# 15. PENANGANAN FILE TERLALU BESAR
# ==========================================

@app.errorhandler(413)
def file_terlalu_besar(error):

    return (
        "Ukuran gambar terlalu besar. Maksimal 8 MB.",
        413
    )


# ==========================================
# 16. JALANKAN APLIKASI
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
