# Sistem Rekomendasi Daur Ulang Sampah

Judul proyek:

**Sistem Rekomendasi Daur Ulang Sampah Menggunakan Artificial Intelligence untuk Mendukung Circular Economy**

## Deskripsi

Aplikasi ini membantu pengguna menentukan rekomendasi pengolahan sampah berdasarkan gambar, kondisi, dan berat sampah. Sistem dapat memakai model YOLOv8 Classification atau TensorFlow/MobileNetV2 yang dilatih dari dataset foto sampah asli, lalu menampilkan jenis sampah, potensi daur ulang, estimasi nilai ekonomi, dan rekomendasi pengolahan.

## Alur Sistem

1. Pengguna upload gambar atau mengambil foto sampah dengan kamera.
2. Sistem membaca gambar sampah.
3. AI mengidentifikasi jenis sampah.
4. Pengguna mengisi kondisi sampah dan berat sampah.
5. Sistem menghitung estimasi nilai ekonomi.
6. Sistem memberikan rekomendasi pengolahan.
7. Sistem menampilkan hasil analisis.

## Alat Yang Dibutuhkan

- Laptop atau PC
- Kamera laptop, webcam, atau kamera HP
- Python
- Visual Studio Code
- Browser

Timbangan digital tidak wajib digunakan karena berat sampah dapat dimasukkan secara manual melalui form aplikasi.

## Library Python

- Streamlit untuk tampilan aplikasi
- Flask untuk API prediksi
- OpenCV untuk preprocessing gambar
- YOLOv8/Ultralytics untuk model klasifikasi utama
- TensorFlow untuk model AI klasifikasi gambar sampah
- MobileNetV2 untuk transfer learning
- Scikit-Learn sebagai fallback/backup model
- Pillow dan NumPy untuk membaca serta mengubah gambar menjadi fitur visual

## Cara Menjalankan Aplikasi

```bash
.venv_tf310\Scripts\python.exe -m streamlit run app.py
```

Untuk menjalankan API Flask:

```bash
.venv_tf310\Scripts\python.exe flask_api.py
```

Endpoint API:

```text
GET  http://127.0.0.1:5000/
POST http://127.0.0.1:5000/predict
```

Field POST `/predict`:

```text
image     : file gambar
condition : Baik/Bersih, Sedang, atau Rusak/Kotor
weight    : berat sampah dalam kg
```

## Cara Membuat Model AI Sungguhan

1. Pastikan gambar sampah ada di folder `dataset/` sesuai kelas.

Struktur dataset yang dipakai sekarang adalah 12 kelas:

```text
dataset/
  Botol_Plastik/
  Botol_Kaca/
  Kertas/
  Kardus/
  Kaleng_Logam/
  Klip_Capit_Besi/
  Pulpen_Plastik/
  Spidol/
  Kain/
  Cermin_Kaca/
  Masker/
  Organik/
```

Target minimal awal adalah 100 gambar per kelas. Semakin banyak variasi gambar, hasil prediksi akan semakin stabil.

2. Cek jumlah gambar:

```bash
.venv_tf310\Scripts\python.exe check_dataset.py
```

3. Pasang library AI:

```bash
pip install -r requirements-ai-optional.txt
```

4. Latih model YOLO yang lebih disarankan untuk kamera:

```bash
.venv_tf310\Scripts\python.exe train_yolo.py --epochs 30 --imgsz 224
```

Model YOLO akan disimpan sebagai:

```text
model/yolo_waste_classifier.pt
```

Jika file tersebut ada, aplikasi otomatis memakai YOLO sebagai model utama.

5. Alternatif: latih model TensorFlow:

```bash
.venv_tf310\Scripts\python.exe train_model.py --epochs 10 --fine-tune-epochs 5
```

6. Jalankan aplikasi:

```bash
streamlit run app.py
```

## Catatan Implementasi

Model YOLO disimpan di folder `model/` dengan nama `yolo_waste_classifier.pt`. Jika model YOLO belum ada, aplikasi akan memakai model TensorFlow `waste_classifier.h5` sebagai fallback.

Catatan: model lama masih berasal dari dataset 6 kelas. Setelah dataset 12 kelas terisi, model harus dilatih ulang agar prediksi bisa membedakan Botol Plastik, Botol Kaca, Spidol, Pulpen Plastik, Masker, Kain, Cermin/Kaca, dan kelas detail lainnya.

Catatan Windows: TensorFlow berjalan melalui virtual environment Python 3.10 di `.venv_tf310`, karena TensorFlow native Windows paling stabil pada Python 3.10.
