"""
============================================================
  APLIKASI PENGOLAHAN CITRA DIGITAL
  Institut Teknologi Bacharuddin Jusuf Habibie
  Prodi Ilmu Komputer - Semester Genap 2023/2024

  Backend : Flask (Python)
  Library : OpenCV, NumPy, Matplotlib, Pillow
============================================================
"""

# ===========================================================
#  BAGIAN 1 — IMPORT LIBRARY
#  Semua library yang dibutuhkan diimport di sini.
#  Jika salah satu gagal diimport → aplikasi tidak bisa jalan.
# ===========================================================

import os           # untuk membaca/membuat folder & path file
import io           # untuk stream data gambar di memori
import base64       # untuk mengubah gambar ke teks base64 (bisa ditampilkan di HTML)
import traceback    # untuk mencetak detail error ke terminal (debug)

# ── Library pengolahan gambar ──────────────────────────────
import cv2          # OpenCV  : library utama pengolahan citra digital
import numpy as np  # NumPy   : merepresentasikan gambar sebagai array angka

# ── Matplotlib untuk histogram ─────────────────────────────
import matplotlib
matplotlib.use('Agg')           # mode tanpa layar (penting! jika tidak ada ini → crash)
import matplotlib.pyplot as plt

# ── Pillow untuk membuka format gambar yang lebih banyak ───
from PIL import Image

# ── Flask : web framework ──────────────────────────────────
from flask import Flask, render_template, request, jsonify

# ── Werkzeug : keamanan nama file ──────────────────────────
from werkzeug.utils import secure_filename


# ===========================================================
#  BAGIAN 2 — KONFIGURASI APLIKASI
# ===========================================================

app = Flask(__name__)

# Secret key untuk keamanan sesi Flask
app.config['SECRET_KEY'] = 'pencit_ith_2024'

# ── Konfigurasi ukuran upload ──────────────────────────────
# PENTING: Tanpa ini, upload file besar akan gagal dengan error 413
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024   # maksimal 32 MB

# ── Folder penyimpanan ─────────────────────────────────────
# os.path.join memastikan path benar di Windows maupun Linux
UPLOAD_FOLDER = os.path.join('static', 'uploads')
RESULT_FOLDER = os.path.join('static', 'results')

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER

# ── Buat folder otomatis saat aplikasi pertama kali dijalankan ─
# exist_ok=True → tidak error jika folder sudah ada
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ── Daftar ekstensi file yang diizinkan ────────────────────
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp'}


# ===========================================================
#  BAGIAN 3 — FUNGSI PEMBANTU (HELPER FUNCTIONS)
#  Fungsi-fungsi kecil yang dipakai berulang kali
# ===========================================================

def allowed_file(filename):
    """
    Cek apakah ekstensi file diizinkan.
    
    Cara kerja:
    - '.' in filename          → pastikan ada titik di nama file
    - rsplit('.', 1)[1].lower() → ambil ekstensi (bagian setelah titik terakhir)
    - cek apakah ada di set ALLOWED_EXTENSIONS
    
    Contoh:
      allowed_file('kucing.jpg')  → True   ✅
      allowed_file('foto.PNG')    → True   ✅ (karena .lower())
      allowed_file('dokumen.pdf') → False  ❌
      allowed_file('tanpatitik')  → False  ❌
    """
    return (
        '.' in filename and
        filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def img_to_base64(img_array, ext='.png'):
    """
    Ubah gambar (array NumPy dari OpenCV) menjadi string base64.
    
    Mengapa perlu base64?
    → Browser tidak bisa langsung membaca array NumPy.
    → Base64 mengubah data biner menjadi teks yang bisa dimasukkan
      ke dalam tag <img src="data:image/png;base64,...">
    
    Alur:
      array NumPy → cv2.imencode → bytes → base64 string → HTML src
    
    Mengembalikan: string seperti "data:image/png;base64,iVBORw0KGgo..."
                   atau None jika gagal
    """
    if img_array is None:
        return None

    # cv2.imencode: ubah array NumPy menjadi bytes format PNG/JPG
    success, buffer = cv2.imencode(ext, img_array)
    if not success:
        return None

    # base64.b64encode: ubah bytes menjadi teks base64
    b64_string = base64.b64encode(buffer).decode('utf-8')

    # Tentukan MIME type berdasarkan ekstensi
    mime = 'image/png' if ext == '.png' else 'image/jpeg'

    # Gabungkan menjadi format data URL yang bisa dipakai di HTML
    return f"data:{mime};base64,{b64_string}"


def load_image(filepath):
    """
    Baca file gambar dari disk menggunakan OpenCV.
    
    PENTING: OpenCV membaca gambar dalam format BGR (Blue-Green-Red),
    BUKAN RGB (Red-Green-Blue) seperti kebanyakan software lain.
    Ini penting saat kita memisahkan channel warna.
    
    Mengembalikan: array NumPy 3D dengan shape (tinggi, lebar, 3)
    Melempar error: jika file tidak ditemukan atau bukan gambar valid
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File tidak ditemukan: {filepath}")

    img = cv2.imread(filepath)

    if img is None:
        raise ValueError(
            f"OpenCV gagal membaca gambar: {filepath}. "
            "Pastikan file tidak rusak dan formatnya didukung."
        )

    return img


def save_result(img_array, filename):
    """
    Simpan gambar hasil proses ke folder results/.
    Mengembalikan path file yang disimpan.
    """
    out_path = os.path.join(RESULT_FOLDER, filename)
    cv2.imwrite(out_path, img_array)
    return out_path


def error_response(message, status_code=400):
    """
    Buat response JSON untuk error.
    
    KUNCI PERBAIKAN: Semua error harus dikembalikan sebagai JSON,
    BUKAN sebagai halaman HTML error.
    Ini yang menyebabkan error "Unexpected token '<'" di frontend.
    
    Contoh output:
      {"success": false, "error": "Nama file kosong"}
    """
    return jsonify({'success': False, 'error': message}), status_code


# ===========================================================
#  BAGIAN 4 — ERROR HANDLER GLOBAL
#  Tangkap semua error Flask dan kembalikan sebagai JSON
#  (BUKAN halaman HTML error yang menyebabkan error di frontend)
# ===========================================================

@app.errorhandler(413)
def file_too_large(e):
    """Tangani error file terlalu besar (413 Request Entity Too Large)"""
    return error_response("File terlalu besar. Maksimal 32 MB.", 413)

@app.errorhandler(404)
def not_found(e):
    """Tangani error halaman tidak ditemukan"""
    return error_response("Endpoint tidak ditemukan.", 404)

@app.errorhandler(500)
def server_error(e):
    """Tangani error server internal"""
    return error_response(f"Error server: {str(e)}", 500)

@app.errorhandler(Exception)
def handle_exception(e):
    """
    Tangkap SEMUA exception yang tidak tertangkap.
    Cetak detail ke terminal untuk debug, kembalikan pesan singkat ke browser.
    """
    # Cetak detail error lengkap ke terminal (untuk developer)
    print("\n" + "="*60)
    print("ERROR TIDAK TERTANGKAP:")
    traceback.print_exc()
    print("="*60 + "\n")

    # Kembalikan pesan singkat ke browser sebagai JSON
    return error_response(f"Terjadi error: {str(e)}", 500)


# ===========================================================
#  BAGIAN 5 — ROUTE HALAMAN UTAMA
# ===========================================================

@app.route('/')
def index():
    """
    Route untuk halaman utama.
    render_template('index.html') mencari file templates/index.html
    """
    return render_template('index.html')


# ===========================================================
#  BAGIAN 6 — ROUTE DEBUG (untuk membantu diagnosa masalah)
# ===========================================================

@app.route('/debug/check')
def debug_check():
    """
    Endpoint khusus untuk mengecek apakah semua library terpasang dengan benar.
    Buka: http://localhost:5000/debug/check
    """
    hasil = {}

    # Cek setiap library satu per satu
    try:
        import cv2
        hasil['opencv'] = f"OK - versi {cv2.__version__}"
    except ImportError as e:
        hasil['opencv'] = f"GAGAL: {e}"

    try:
        import numpy as np
        hasil['numpy'] = f"OK - versi {np.__version__}"
    except ImportError as e:
        hasil['numpy'] = f"GAGAL: {e}"

    try:
        import matplotlib
        hasil['matplotlib'] = f"OK - versi {matplotlib.__version__}"
    except ImportError as e:
        hasil['matplotlib'] = f"GAGAL: {e}"

    try:
        from PIL import Image
        import PIL
        hasil['pillow'] = f"OK - versi {PIL.__version__}"
    except ImportError as e:
        hasil['pillow'] = f"GAGAL: {e}"

    # Cek folder
    hasil['folder_uploads'] = (
        "ADA" if os.path.exists(UPLOAD_FOLDER) else "TIDAK ADA - akan dibuat"
    )
    hasil['folder_results'] = (
        "ADA" if os.path.exists(RESULT_FOLDER) else "TIDAK ADA - akan dibuat"
    )

    # Buat folder jika belum ada
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(RESULT_FOLDER, exist_ok=True)

    return jsonify({
        'status'     : 'Server berjalan normal',
        'pengecekan' : hasil,
        'pesan'      : 'Semua OK jika tidak ada tulisan GAGAL di atas'
    })


# ===========================================================
#  BAGIAN 7 — FITUR WAJIB: UPLOAD GAMBAR
# ===========================================================

@app.route('/upload', methods=['POST'])
def upload_image():
    """
    Menerima gambar yang diupload dari browser.

    Cara kerja:
    1. Browser mengirim file via form multipart/form-data
    2. Flask menerima file di request.files['file']
    3. Kita validasi nama dan ekstensinya
    4. Simpan ke folder static/uploads/
    5. Baca kembali untuk mendapat info dimensi
    6. Kembalikan info + preview base64 sebagai JSON

    PENTING: Seluruh proses dibungkus try-except sehingga
    jika ada error, kita kembalikan JSON (bukan HTML error page).
    """
    try:
        # ── Langkah 1: Cek apakah ada file dalam request ──────
        if 'file' not in request.files:
            return error_response(
                "Tidak ada file yang dikirim. "
                "Pastikan input form menggunakan name='file'."
            )

        file = request.files['file']

        # ── Langkah 2: Cek apakah user memilih file ───────────
        if file.filename == '' or file.filename is None:
            return error_response("Tidak ada file yang dipilih.")

        # ── Langkah 3: Cek ekstensi file ──────────────────────
        if not allowed_file(file.filename):
            return error_response(
                f"Format '{file.filename.rsplit('.',1)[-1]}' tidak didukung. "
                "Gunakan: JPG, PNG, BMP, TIFF, atau WEBP."
            )

        # ── Langkah 4: Amankan nama file ──────────────────────
        # secure_filename mencegah nama berbahaya seperti "../../../etc/passwd"
        # Contoh: "my photo!.jpg" → "my_photo_.jpg"
        filename  = secure_filename(file.filename)

        # Jika nama file jadi kosong setelah di-secure (misal nama hanya simbol)
        if not filename:
            filename = 'uploaded_image.jpg'

        # ── Langkah 5: Simpan file ke disk ────────────────────
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)

        # Verifikasi file benar-benar tersimpan
        if not os.path.exists(save_path):
            return error_response("Gagal menyimpan file ke disk.")

        # ── Langkah 6: Baca kembali untuk info dimensi ────────
        img = load_image(save_path)

        # Ambil dimensi gambar
        tinggi, lebar = img.shape[:2]
        jumlah_channel = img.shape[2] if len(img.shape) == 3 else 1

        # ── Langkah 7: Buat preview base64 ────────────────────
        # Resize ke max 800px untuk preview agar tidak terlalu besar
        preview_img = img.copy()
        max_preview = 800
        if lebar > max_preview or tinggi > max_preview:
            skala = max_preview / max(lebar, tinggi)
            preview_img = cv2.resize(
                img,
                (int(lebar * skala), int(tinggi * skala))
            )

        preview_b64 = img_to_base64(preview_img)

        # ── Langkah 8: Kembalikan respons JSON ────────────────
        ukuran_kb = round(os.path.getsize(save_path) / 1024, 1)

        return jsonify({
            'success'  : True,
            'filename' : filename,
            'width'    : lebar,
            'height'   : tinggi,
            'channels' : jumlah_channel,
            'size_kb'  : ukuran_kb,
            'preview'  : preview_b64,
            'message'  : (
                f"Gambar berhasil diupload: {lebar}×{tinggi} px, "
                f"{jumlah_channel} channel, {ukuran_kb} KB"
            )
        })

    except FileNotFoundError as e:
        return error_response(f"File tidak ditemukan: {str(e)}")
    except ValueError as e:
        return error_response(f"Format gambar tidak valid: {str(e)}")
    except Exception as e:
        # Cetak detail error ke terminal
        print(f"\n[ERROR /upload] {type(e).__name__}: {e}")
        traceback.print_exc()
        return error_response(
            f"Upload gagal: {str(e)}. "
            "Periksa terminal untuk detail lengkap."
        )


# ===========================================================
#  BAGIAN 8 — FITUR WAJIB: GRAYSCALE
# ===========================================================

@app.route('/process/grayscale', methods=['POST'])
def to_grayscale():
    """
    Mengubah gambar berwarna (RGB) menjadi grayscale (abu-abu).

    Teori:
    Setiap piksel RGB memiliki 3 nilai (R, G, B).
    Grayscale menggunakan 1 nilai intensitas cahaya.

    Rumus konversi (standar ITU-R BT.601):
        Y = 0.299×R + 0.587×G + 0.114×B

    Angka berbeda karena mata manusia lebih sensitif terhadap
    warna hijau daripada merah atau biru.

    cv2.COLOR_BGR2GRAY mengimplementasikan rumus ini secara otomatis.
    """
    try:
        # Ambil data JSON dari request
        data     = request.get_json()
        if not data:
            return error_response("Request body harus berformat JSON.")

        filename = data.get('filename', '').strip()
        if not filename:
            return error_response("Nama file tidak boleh kosong.")

        # Baca gambar dari disk
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
        img      = load_image(filepath)

        # ── PROSES UTAMA: Konversi BGR → Grayscale ────────────
        # cv2.cvtColor : fungsi konversi format warna di OpenCV
        # cv2.COLOR_BGR2GRAY : kode untuk konversi BGR ke grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Simpan dan kembalikan hasil
        out_name = f'gray_{filename}'
        save_result(gray, out_name)

        return jsonify({
            'success' : True,
            'result'  : img_to_base64(gray),
            'info'    : f'Dimensi: {gray.shape[1]}×{gray.shape[0]}, 1 channel',
            'analysis': (
                'Gambar berhasil dikonversi ke grayscale. '
                'Setiap piksel kini hanya punya 1 nilai (0=hitam, 255=putih). '
                'Rumus: Y = 0.299R + 0.587G + 0.114B'
            )
        })

    except Exception as e:
        traceback.print_exc()
        return error_response(f"Gagal proses grayscale: {str(e)}")


# ===========================================================
#  BAGIAN 9 — FITUR WAJIB: CITRA BINER
# ===========================================================

@app.route('/process/binary', methods=['POST'])
def to_binary():
    """
    Mengubah gambar menjadi citra biner (hanya hitam dan putih).

    Dua metode (sesuai BAB 5 modul):

    1. THRESH_BINARY (manual):
       - Pengguna menentukan nilai threshold sendiri
       - Piksel >= threshold → 255 (putih)
       - Piksel <  threshold → 0   (hitam)

    2. THRESH_OTSU (otomatis):
       - Algoritma Otsu menghitung threshold terbaik secara otomatis
       - Caranya: mencari nilai yang MEMINIMALKAN varians dalam kelas
       - Lebih akurat untuk gambar dengan distribusi piksel bimodal
    """
    try:
        data      = request.get_json()
        filename  = data.get('filename', '').strip()
        method    = data.get('method', 'manual')
        threshold = int(data.get('threshold', 127))

        if not filename:
            return error_response("Nama file tidak boleh kosong.")

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
        img      = load_image(filepath)

        # Konversi ke grayscale dulu (wajib sebelum thresholding)
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        # ── PROSES UTAMA ───────────────────────────────────────
        if method == 'otsu':
            # THRESH_OTSU: threshold dihitung otomatis oleh OpenCV
            # Nilai 130 adalah hint awal, akan diganti oleh Otsu
            ret, bw = cv2.threshold(gray, 130, 255, cv2.THRESH_OTSU)
            info = f'Otsu — threshold otomatis: {int(ret)}'
        else:
            # THRESH_BINARY: threshold ditentukan manual oleh user
            ret, bw = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
            info = f'Manual — threshold: {threshold}'

        # Hitung statistik untuk analisis
        total       = bw.size
        putih_pct   = round(np.sum(bw == 255) / total * 100, 1)
        hitam_pct   = round(100 - putih_pct, 1)

        out_name = f'binary_{method}_{filename}'
        save_result(bw, out_name)

        return jsonify({
            'success'  : True,
            'result'   : img_to_base64(bw),
            'info'     : info,
            'analysis' : (
                f'{info}. '
                f'Piksel putih: {putih_pct}%, hitam: {hitam_pct}%. '
                'Citra biner hanya memiliki nilai 0 atau 255.'
            )
        })

    except Exception as e:
        traceback.print_exc()
        return error_response(f"Gagal proses binary: {str(e)}")


# ===========================================================
#  BAGIAN 10 — FITUR WAJIB: OPERASI ARITMATIKA
# ===========================================================

@app.route('/process/arithmetic', methods=['POST'])
def arithmetic_operation():
    """
    Operasi aritmatika pada piksel gambar (sesuai BAB 2 modul).

    Operasi 1 gambar:
    - brightness : tambah/kurangi nilai setiap piksel (+ konstanta)
    - contrast   : kalikan nilai setiap piksel (* faktor)
    - negative   : balik nilai piksel (255 - nilai)

    Operasi 2 gambar:
    - add        : jumlahkan dua gambar, nilai max 255 (saturasi)
    - subtract   : kurangi dua gambar, nilai min 0 (saturasi)
    - weighted   : campur dua gambar dengan bobot tertentu
    """
    try:
        data      = request.get_json()
        filename  = data.get('filename', '').strip()
        operation = data.get('operation', 'brightness')
        value     = float(data.get('value', 50))
        filename2 = data.get('filename2', '').strip()

        if not filename:
            return error_response("Nama file tidak boleh kosong.")

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
        img      = load_image(filepath)
        img_rs   = cv2.resize(img, (300, 300))

        result = None
        info   = ''

        # ── Operasi 1 gambar ───────────────────────────────────
        if operation == 'brightness':
            # convertScaleAbs: dst = |alpha*src + beta|
            # alpha=1 (tidak ubah kontras), beta=nilai kecerahan
            result = cv2.convertScaleAbs(img_rs, alpha=1.0, beta=value)
            info   = f'Kecerahan ditambah {int(value)} ke setiap piksel'

        elif operation == 'contrast':
            alpha  = value / 50.0  # normalisasi: 50 = tidak berubah (1x)
            result = cv2.convertScaleAbs(img_rs, alpha=alpha, beta=0)
            info   = f'Kontras × {alpha:.2f}'

        elif operation == 'negative':
            # bitwise_not: setiap bit dibalik → 255 - nilai piksel
            result = cv2.bitwise_not(img_rs)
            info   = 'Citra negatif: setiap piksel = 255 - nilai asli'

        # ── Operasi 2 gambar ───────────────────────────────────
        elif operation in ('add', 'subtract', 'weighted'):
            if not filename2:
                return error_response(
                    f"Operasi '{operation}' membutuhkan 2 gambar. "
                    "Upload gambar kedua terlebih dahulu."
                )

            filepath2 = os.path.join(
                app.config['UPLOAD_FOLDER'], secure_filename(filename2)
            )
            img2    = load_image(filepath2)
            img2_rs = cv2.resize(img2, (300, 300))

            if operation == 'add':
                # cv2.add: penjumlahan dengan saturasi (tidak overflow > 255)
                result = cv2.add(img_rs, img2_rs)
                info   = 'Penjumlahan 2 gambar (saturasi di 255)'

            elif operation == 'subtract':
                # cv2.subtract: pengurangan dengan saturasi (tidak underflow < 0)
                result = cv2.subtract(img_rs, img2_rs)
                info   = 'Pengurangan gambar 1 − gambar 2 (saturasi di 0)'

            elif operation == 'weighted':
                # addWeighted: alpha*img1 + beta*img2 + gamma
                alpha  = value / 100.0
                result = cv2.addWeighted(img_rs, alpha, img2_rs, 1 - alpha, 0)
                info   = f'Blending: {alpha:.0%} gambar 1 + {1-alpha:.0%} gambar 2'
        else:
            result = img_rs
            info   = 'Operasi tidak dikenali, tampilkan gambar asli'

        out_name = f'arith_{operation}_{filename}'
        save_result(result, out_name)

        return jsonify({
            'success'  : True,
            'result'   : img_to_base64(result),
            'info'     : info,
            'analysis' : (
                f'Operasi "{operation}" selesai. {info}. '
                'Operasi aritmatika memanipulasi nilai piksel secara langsung.'
            )
        })

    except Exception as e:
        traceback.print_exc()
        return error_response(f"Gagal operasi aritmatika: {str(e)}")


# ===========================================================
#  BAGIAN 11 — FITUR WAJIB: OPERASI LOGIKA (BITWISE)
# ===========================================================

@app.route('/process/logic', methods=['POST'])
def logic_operation():
    """
    Operasi logika bitwise pada citra.

    Bekerja pada level BIT dari setiap nilai piksel (0–255).
    Nilai 200 dalam biner = 11001000

    Contoh AND:
      Piksel A = 200 = 11001000
      Piksel B = 150 = 10010110
      A AND B  = 128 = 10000000

    - AND : terang hanya di area yang sama-sama terang
    - OR  : terang jika salah satu terang
    - XOR : terang jika nilainya berbeda
    - NOT : balik semua bit (sama dengan negatif)
    """
    try:
        data      = request.get_json()
        filename  = data.get('filename', '').strip()
        operation = data.get('operation', 'not')
        filename2 = data.get('filename2', '').strip()

        if not filename:
            return error_response("Nama file tidak boleh kosong.")

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
        img      = load_image(filepath)
        img_rs   = cv2.resize(img, (300, 300))

        result = None
        info   = ''

        if operation == 'not':
            result = cv2.bitwise_not(img_rs)
            info   = 'NOT: semua bit dibalik pada setiap piksel'

        elif operation in ('and', 'or', 'xor'):
            if not filename2:
                return error_response(
                    f"Operasi '{operation.upper()}' membutuhkan 2 gambar."
                )

            filepath2 = os.path.join(
                app.config['UPLOAD_FOLDER'], secure_filename(filename2)
            )
            img2    = load_image(filepath2)
            img2_rs = cv2.resize(img2, (300, 300))

            if operation == 'and':
                result = cv2.bitwise_and(img_rs, img2_rs)
                info   = 'AND: piksel terang hanya di area yang sama-sama terang'
            elif operation == 'or':
                result = cv2.bitwise_or(img_rs, img2_rs)
                info   = 'OR: piksel terang jika salah satu gambar terang'
            elif operation == 'xor':
                result = cv2.bitwise_xor(img_rs, img2_rs)
                info   = 'XOR: piksel terang jika nilainya berbeda antara 2 gambar'
        else:
            result = img_rs
            info   = 'Operasi tidak dikenali'

        out_name = f'logic_{operation}_{filename}'
        save_result(result, out_name)

        return jsonify({
            'success'  : True,
            'result'   : img_to_base64(result),
            'info'     : info,
            'analysis' : (
                f'Operasi logika "{operation.upper()}" selesai. {info}. '
                'Operasi bitwise bekerja pada level bit dari nilai piksel.'
            )
        })

    except Exception as e:
        traceback.print_exc()
        return error_response(f"Gagal operasi logika: {str(e)}")


# ===========================================================
#  BAGIAN 12 — FITUR OPTIONAL (10 poin): HISTOGRAM
# ===========================================================

@app.route('/process/histogram', methods=['POST'])
def show_histogram():
    """
    Membuat histogram citra (sesuai BAB 3 modul).

    Histogram = grafik yang menunjukkan BERAPA BANYAK piksel
    yang memiliki setiap nilai intensitas (0–255).

    Sumbu X = nilai intensitas piksel (0 = hitam, 255 = putih)
    Sumbu Y = jumlah piksel dengan intensitas tersebut

    Tiga jenis:
    1. grayscale  : histogram 1 channel setelah konversi abu-abu
    2. rgb        : histogram 3 channel (R, G, B) dalam satu grafik
    3. equalized  : histogram setelah ekualisasi (pemerataan kontras)
    """
    try:
        data      = request.get_json()
        filename  = data.get('filename', '').strip()
        hist_type = data.get('type', 'grayscale')

        if not filename:
            return error_response("Nama file tidak boleh kosong.")

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
        img      = load_image(filepath)

        # Buat figure matplotlib dengan 2 subplot
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.patch.set_facecolor('#1a1a2e')
        for ax in axes:
            ax.set_facecolor('#16213e')
            ax.tick_params(colors='white')
            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')
            ax.title.set_color('white')
            for spine in ax.spines.values():
                spine.set_edgecolor('#444')

        result_img = None
        info       = ''

        # ── Histogram Grayscale ────────────────────────────────
        if hist_type == 'grayscale':
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # cv2.calcHist([gambar], [channel], mask, [jumlah_bin], [range])
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])

            axes[0].imshow(gray, cmap='gray')
            axes[0].set_title('Citra Grayscale', fontsize=11, fontweight='bold')
            axes[0].axis('off')

            axes[1].plot(hist, color='#00d4ff', linewidth=1.5)
            axes[1].fill_between(range(256), hist.flatten(), alpha=0.3, color='#00d4ff')
            axes[1].set_title('Histogram Grayscale', fontsize=11, fontweight='bold')
            axes[1].set_xlabel('Nilai Piksel (0–255)')
            axes[1].set_ylabel('Jumlah Piksel')

            result_img = gray
            info = f'Nilai piksel paling banyak: {int(np.argmax(hist))}'

        # ── Histogram RGB ──────────────────────────────────────
        elif hist_type == 'rgb':
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[0].imshow(img_rgb)
            axes[0].set_title('Citra RGB Asli', fontsize=11, fontweight='bold')
            axes[0].axis('off')

            # Plot tiap channel (OpenCV: channel 0=B, 1=G, 2=R)
            for i, (warna, label) in enumerate(
                [('#4169E1', 'Blue'), ('#00C853', 'Green'), ('#FF1744', 'Red')]
            ):
                hist = cv2.calcHist([img], [i], None, [256], [0, 256])
                axes[1].plot(hist, color=warna, linewidth=1.5, label=label, alpha=0.85)

            axes[1].set_title('Color Histogram', fontsize=11, fontweight='bold')
            axes[1].set_xlabel('Nilai Piksel (0–255)')
            axes[1].set_ylabel('Jumlah Piksel')
            axes[1].legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white')
            axes[1].set_xlim([0, 256])
            result_img = img
            info = 'Histogram 3 channel (B, G, R) dalam satu grafik'

        # ── Ekualisasi Histogram ───────────────────────────────
        elif hist_type == 'equalized':
            gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # equalizeHist: meratakan distribusi histogram untuk meningkatkan kontras
            eq      = cv2.equalizeHist(gray)
            h_before = cv2.calcHist([gray], [0], None, [256], [0, 256])
            h_after  = cv2.calcHist([eq],   [0], None, [256], [0, 256])

            axes[0].plot(h_before, color='#ff6b6b', label='Sebelum')
            axes[0].plot(h_after,  color='#51cf66', label='Sesudah', alpha=0.8)
            axes[0].set_title('Sebelum vs Sesudah Ekualisasi', fontsize=10, fontweight='bold')
            axes[0].legend(facecolor='#1a1a2e', edgecolor='#444', labelcolor='white')

            axes[1].imshow(eq, cmap='gray')
            axes[1].set_title('Citra Hasil Ekualisasi', fontsize=10, fontweight='bold')
            axes[1].axis('off')

            result_img = eq
            info = 'Ekualisasi histogram menyebarkan distribusi piksel secara merata'

        # Simpan grafik histogram ke buffer (bukan ke file disk)
        plt.tight_layout(pad=1.5)
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight',
                    facecolor=fig.get_facecolor(), dpi=120)
        buf.seek(0)
        hist_b64 = 'data:image/png;base64,' + base64.b64encode(buf.read()).decode()
        plt.close(fig)
        buf.close()

        out_name = f'hist_{hist_type}_{filename}'
        if result_img is not None:
            save_result(result_img, out_name)

        return jsonify({
            'success'   : True,
            'histogram' : hist_b64,
            'result'    : img_to_base64(result_img) if result_img is not None else None,
            'info'      : info,
            'analysis'  : (
                f'Histogram "{hist_type}" berhasil dibuat. {info}. '
                'Histogram memperlihatkan distribusi intensitas piksel.'
            )
        })

    except Exception as e:
        traceback.print_exc()
        return error_response(f"Gagal buat histogram: {str(e)}")


# ===========================================================
#  BAGIAN 13 — FITUR OPTIONAL (20 poin): IMAGE FILTERING
# ===========================================================

@app.route('/process/filter', methods=['POST'])
def apply_filter():
    """
    Proses konvolusi / image filtering (sesuai BAB 4 modul).

    Konvolusi = operasi matematika yang menggeser kernel (matriks kecil)
    ke setiap piksel, mengalikan nilai piksel sekitar dengan bobot kernel,
    lalu menjumlahkan hasilnya.

    Nilai kernel menentukan efek:
    - Semua sama (mean)   → blur / penghalusan
    - Bobot tengah besar  → sharpen / penajaman
    - Deteksi perbedaan   → edge detection / deteksi tepi
    """
    try:
        data        = request.get_json()
        filename    = data.get('filename', '').strip()
        filter_type = data.get('filter', 'blur_mean')

        if not filename:
            return error_response("Nama file tidak boleh kosong.")

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
        img      = load_image(filepath)

        result = None
        info   = ''
        kernel = None

        # ── Pilih dan terapkan filter ──────────────────────────

        if filter_type == 'zero_kernel':
            # Kernel 0: semua nilai nol → tidak ada piksel yang lolos → hitam
            kernel = np.zeros((3, 3), np.float32)
            result = cv2.filter2D(src=img, ddepth=-1, kernel=kernel)
            info   = 'Kernel 3×3 bernilai 0: hasil gambar hitam total'

        elif filter_type == 'blur_mean':
            # Kernel mean: rata-rata 9 piksel → efek blur
            # np.ones membuat matriks 3×3 berisi 1, dibagi 9 = rata-rata
            kernel = np.ones((3, 3), np.float32) / 9
            result = cv2.filter2D(src=img, ddepth=-1, kernel=kernel)
            info   = 'Kernel Mean 3×3 (1/9): blur ringan'

        elif filter_type == 'blur_mean5':
            kernel = np.ones((5, 5), np.float32) / 25
            result = cv2.filter2D(src=img, ddepth=-1, kernel=kernel)
            info   = 'Kernel Mean 5×5 (1/25): blur lebih kuat'

        elif filter_type == 'blur_gaussian':
            # Kernel Gaussian: bobot mengikuti distribusi bell curve
            # Piksel di tengah lebih berpengaruh dari yang jauh
            kernel = np.array([[1,2,1],[2,4,2],[1,2,1]], np.float32) / 16
            result = cv2.filter2D(src=img, ddepth=-1, kernel=kernel)
            info   = 'Kernel Gaussian 3×3: blur natural'

        elif filter_type == 'blur_gaussian_cv':
            result = cv2.GaussianBlur(src=img, ksize=(5, 5), sigmaX=0, sigmaY=0)
            info   = 'GaussianBlur OpenCV 5×5'

        elif filter_type == 'sharpen':
            # Nilai tengah +5, sekitar -1: memperkuat perbedaan antar piksel
            kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], np.float32)
            result = cv2.filter2D(src=img, ddepth=-1, kernel=kernel)
            info   = 'Sharpen: mempertajam detail dan tepi gambar'

        elif filter_type == 'edge_sobel':
            # Sobel: mendeteksi gradient (perubahan cepat) secara horizontal
            kernel = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], np.float32)
            result = cv2.filter2D(src=img, ddepth=-1, kernel=kernel)
            info   = 'Sobel: deteksi tepi vertikal'

        elif filter_type == 'edge_laplacian':
            gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            lap    = cv2.Laplacian(gray, cv2.CV_64F)
            result = cv2.convertScaleAbs(lap)
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
            info   = 'Laplacian: deteksi tepi semua arah'

        elif filter_type == 'edge_canny':
            gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges  = cv2.Canny(gray, 100, 200)
            result = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            info   = 'Canny: deteksi tepi presisi tinggi'

        else:
            result = img
            info   = 'Filter tidak dikenali, tampilkan gambar asli'

        out_name = f'filter_{filter_type}_{filename}'
        save_result(result, out_name)

        return jsonify({
            'success'   : True,
            'result'    : img_to_base64(result),
            'info'      : info,
            'kernel'    : kernel.tolist() if kernel is not None else None,
            'analysis'  : (
                f'Filter "{filter_type}" diterapkan. {info}.'
            )
        })

    except Exception as e:
        traceback.print_exc()
        return error_response(f"Gagal terapkan filter: {str(e)}")


# ===========================================================
#  BAGIAN 14 — FITUR OPTIONAL (30 poin): MORFOLOGI
# ===========================================================

@app.route('/process/morphology', methods=['POST'])
def morphology_operation():
    """
    Operasi morfologi pada citra biner.

    Morfologi bekerja berdasarkan BENTUK menggunakan Structuring Element (SE).
    SE adalah matriks kecil yang mendefinisikan "tetangga" suatu piksel.

    Operasi:
    - Dilasi   : perbesar objek (tambah piksel putih di tepi)
    - Erosi    : perkecil objek (hapus piksel putih di tepi)
    - Opening  : Erosi lalu Dilasi → hilangkan noise kecil
    - Closing  : Dilasi lalu Erosi → tutup lubang kecil
    - Gradient : Dilasi - Erosi    → tampilkan garis tepi saja

    Structuring Element (SE):
    - Rect    : persegi → pengaruhi semua arah sama rata
    - Ellipse : elips   → pengaruhi lebih halus di sudut
    - Cross   : salib   → hanya pengaruhi atas/bawah/kiri/kanan
    - Diamond : berlian → custom, campuran elips dan cross
    """
    try:
        data      = request.get_json()
        filename  = data.get('filename', '').strip()
        operation = data.get('operation', 'dilasi')
        se_shape  = data.get('se_shape', 'rect')
        se_size   = int(data.get('se_size', 5))

        if not filename:
            return error_response("Nama file tidak boleh kosong.")

        # Pastikan ukuran SE valid (harus ganjil)
        if se_size < 3:
            se_size = 3
        if se_size % 2 == 0:
            se_size += 1  # jadikan ganjil

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
        img      = load_image(filepath)

        # Konversi ke biner (morfologi bekerja pada citra biner)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_OTSU)

        # ── Buat Structuring Element ───────────────────────────
        se_map = {
            'rect'    : cv2.MORPH_RECT,
            'ellipse' : cv2.MORPH_ELLIPSE,
            'cross'   : cv2.MORPH_CROSS,
        }

        if se_shape in se_map:
            kernel = cv2.getStructuringElement(se_map[se_shape], (se_size, se_size))
        elif se_shape == 'diamond':
            # Buat SE berlian secara manual
            half   = se_size // 2
            kernel = np.zeros((se_size, se_size), np.uint8)
            for i in range(se_size):
                for j in range(se_size):
                    if abs(i - half) + abs(j - half) <= half:
                        kernel[i, j] = 1
        else:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (se_size, se_size))

        # ── Terapkan operasi morfologi ─────────────────────────
        morph_map = {
            'dilasi'   : cv2.MORPH_DILATE,
            'erosi'    : cv2.MORPH_ERODE,
            'opening'  : cv2.MORPH_OPEN,
            'closing'  : cv2.MORPH_CLOSE,
            'gradient' : cv2.MORPH_GRADIENT,
            'tophat'   : cv2.MORPH_TOPHAT,
            'blackhat' : cv2.MORPH_BLACKHAT,
        }

        if operation in morph_map:
            result = cv2.morphologyEx(binary, morph_map[operation], kernel)
            info   = f'{operation} dengan SE {se_shape} {se_size}×{se_size}'
        else:
            result = binary
            info   = 'Operasi tidak dikenali'

        # Statistik perubahan piksel
        putih_sebelum = int(np.sum(binary == 255))
        putih_sesudah = int(np.sum(result  == 255))
        selisih_pct   = round(
            (putih_sesudah - putih_sebelum) / max(putih_sebelum, 1) * 100, 2
        )

        out_name = f'morph_{operation}_{se_shape}_{filename}'
        save_result(result, out_name)

        # Buat gambar perbandingan: asli | gray | biner | hasil
        ukuran = (200, 200)
        perband = np.hstack([
            cv2.resize(img,    ukuran),
            cv2.cvtColor(cv2.resize(gray,   ukuran), cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(cv2.resize(binary, ukuran), cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(cv2.resize(result, ukuran), cv2.COLOR_GRAY2BGR),
        ])

        return jsonify({
            'success'      : True,
            'result'       : img_to_base64(result),
            'comparison'   : img_to_base64(perband),
            'info'         : info,
            'kernel'       : kernel.tolist(),
            'white_before' : putih_sebelum,
            'white_after'  : putih_sesudah,
            'diff_pct'     : selisih_pct,
            'analysis'     : (
                f'Morfologi "{operation}" dengan SE {se_shape} {se_size}×{se_size}. '
                f'Piksel putih: {putih_sebelum:,} → {putih_sesudah:,} '
                f'({selisih_pct:+.1f}%).'
            )
        })

    except Exception as e:
        traceback.print_exc()
        return error_response(f"Gagal proses morfologi: {str(e)}")


# ===========================================================
#  BAGIAN 15 — ENTRY POINT
#  Bagian ini dijalankan saat kamu ketik: python app.py
# ===========================================================

if __name__ == '__main__':
    print()
    print("=" * 55)
    print("  APLIKASI PENGOLAHAN CITRA DIGITAL")
    print("  Prodi Ilmu Komputer — ITH Parepare")
    print("=" * 55)
    print(f"  Upload folder : {os.path.abspath(UPLOAD_FOLDER)} ✓")
    print(f"  Result folder : {os.path.abspath(RESULT_FOLDER)} ✓")
    print()
    print("  Buka browser  : http://localhost:5000")
    print("  Cek library   : http://localhost:5000/debug/check")
    print("=" * 55)
    print()

    # debug=True : Flask otomatis reload jika file diubah
    # host='0.0.0.0' : bisa diakses dari perangkat lain di jaringan yang sama
    app.run(debug=True, host='0.0.0.0', port=5000)