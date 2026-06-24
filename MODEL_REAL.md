# Versi AI Sungguhan

Versi ini memakai model TensorFlow/MobileNetV2 sungguhan yang dilatih dari foto sampah asli, bukan simulasi. Implementasi saat ini memakai TensorFlow untuk model utama, OpenCV untuk preprocessing gambar, Streamlit untuk aplikasi, dan Flask untuk API.

## Langkah

1. Masukkan dataset gambar ke folder `dataset/`.
2. Pasang library AI:

```bash
pip install -r requirements-ai-optional.txt
```

3. Latih model:

```bash
.venv_tf310\Scripts\python.exe train_model.py --epochs 12
```

4. Jalankan aplikasi:

```bash
streamlit run app.py
```

## Output Training

Setelah training selesai, sistem membuat:

```text
model/waste_classifier.h5
model/labels.json
```

File itu akan dipakai otomatis oleh `app.py` untuk prediksi gambar sampah.

Model TensorFlow memakai RealWaste dengan 1.800 gambar, yaitu 300 gambar per kelas. Model terbaru mencapai akurasi validasi sekitar 83,06%.

## Kesesuaian Modul

- TensorFlow: dipakai sebagai model utama MobileNetV2 transfer learning.
- OpenCV: dipakai untuk resize, denoise, dan normalisasi gambar.
- Flask: tersedia di `flask_api.py` untuk API prediksi.
- Streamlit: tersedia di `app.py` untuk tampilan aplikasi.

## Alat Fisik

Alat fisik yang dibutuhkan:

- Laptop atau PC
- Kamera laptop, webcam, atau kamera HP

Timbangan digital tidak wajib. Berat sampah tetap bisa diinput manual melalui aplikasi.
