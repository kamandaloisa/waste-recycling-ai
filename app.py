import base64
from pathlib import Path

import streamlit as st

from excel_records import XLSX_PATH, append_analysis_record, read_latest_records
from mysql_records import MySQLRecordError, read_latest_mysql_records, save_analysis_record
from waste_ai import (
    CONDITION_MULTIPLIER,
    LOW_CONFIDENCE_THRESHOLD,
    WASTE_DATABASE,
    classify_image_with_scores,
    load_classifier,
    prepare_image,
    recommendation_for,
)


cache_resource = getattr(st, "cache_resource", None)
if cache_resource is None:
    cache_resource = st.cache(allow_output_mutation=True)


@cache_resource
def memuat_model_ai():
    return load_classifier()


LOGO_PATH = Path(__file__).parent / "assets" / "logo-recycle.png"
if LOGO_PATH.exists():
    logo_base64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    logo_data_uri = f"data:image/png;base64,{logo_base64}"
else:
    logo_data_uri = ""


st.set_page_config(
    page_title="AI Waste-to-Recycling Recommendation System",
    layout="wide",
)

st.markdown(
    """
<style>
html, body, [class*="css"] {
    font-family: "Segoe UI", Arial, sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #eef8ee 0%, #f7fbf4 42%, #ffffff 100%);
    color: #173421;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #dff2df 0%, #f4fbef 100%);
    border-right: 1px solid #b9d8b8;
}

section[data-testid="stSidebar"] > div {
    padding-top: 2.2rem;
}

section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #164c2f;
}

.nature-hero {
    display: flex;
    align-items: center;
    gap: 18px;
    padding: 26px 28px;
    margin-bottom: 22px;
    border-radius: 12px;
    background: linear-gradient(135deg, #14532d 0%, #1f7a3d 52%, #7dbb5f 100%);
    color: #ffffff;
    box-shadow: 0 16px 38px rgba(31, 122, 61, 0.24);
}

.nature-logo {
    width: 88px;
    height: 88px;
    flex: 0 0 88px;
    border-radius: 22px;
    background: rgba(255, 255, 255, 0.92);
    padding: 9px;
    box-shadow: 0 14px 30px rgba(7, 46, 24, 0.18), inset 0 0 0 1px rgba(255, 255, 255, 0.8);
}

.nature-logo img {
    width: 100%;
    height: 100%;
    display: block;
    object-fit: contain;
    border-radius: 15px;
}

.nature-hero-text {
    min-width: 0;
}

.nature-hero h1 {
    margin: 0;
    font-size: 34px;
    line-height: 1.15;
    letter-spacing: 0;
    color: #ffffff !important;
}

.nature-hero p {
    margin: 8px 0 0;
    font-size: 16px;
    color: #e8f7df;
}

@media (max-width: 700px) {
    .nature-hero {
        align-items: flex-start;
        gap: 12px;
        padding: 22px 18px;
    }

    .nature-logo {
        width: 64px;
        height: 64px;
        flex-basis: 64px;
        padding: 7px;
        border-radius: 14px;
    }

    .nature-hero h1 {
        font-size: 26px;
    }
}

.stButton > button,
button[kind="primary"] {
    background: #1f7a3d !important;
    color: #ffffff !important;
    border: 0 !important;
    border-radius: 8px !important;
}

.stFileUploader,
.stCameraInput,
.stAlert,
div[data-testid="stMetric"],
div[data-testid="stDataFrame"],
table {
    border-radius: 10px !important;
}

div[data-testid="stMetric"] {
    background: #f3fbef;
    border: 1px solid #c8dfbf;
    padding: 12px 14px;
    box-shadow: 0 8px 20px rgba(42, 93, 56, 0.08);
}

div[data-testid="stMetricLabel"] {
    color: #45664b;
}

div[data-testid="stMetricValue"] {
    color: #14532d;
}

.stSuccess {
    background: #e5f6df !important;
    border-left: 5px solid #2f8f46 !important;
}

hr {
    border: 0;
    height: 1px;
    background: #b9d8b8;
}

h2, h3 {
    color: #164c2f;
}

a,
a:visited {
    color: #1f7a3d !important;
}

input:focus,
textarea:focus,
select:focus,
button:focus {
    border-color: #2f8f46 !important;
    box-shadow: 0 0 0 1px #2f8f46 !important;
    outline-color: #2f8f46 !important;
}

div[role="radiogroup"] label,
.stSelectbox label,
.stNumberInput label,
.stFileUploader label {
    color: #173421 !important;
}

.stWarning {
    background: #eef8de !important;
    border-left: 5px solid #7dbb5f !important;
    color: #173421 !important;
}

[data-baseweb="radio"] div,
[data-baseweb="select"] div {
    border-color: #b9d8b8 !important;
}

div[data-testid="stDecoration"] {
    background-image: linear-gradient(90deg, #14532d, #1f7a3d, #7dbb5f) !important;
}

header[data-testid="stHeader"] {
    background: #ffffff !important;
}

button[kind="header"],
button[data-testid="baseButton-header"] {
    color: #164c2f !important;
}

</style>

<div class="nature-hero">
    <div class="nature-logo" aria-label="Logo sistem daur ulang sampah">
        <img src="{{LOGO_DATA_URI}}" alt="Logo daur ulang sampah">
    </div>
    <div class="nature-hero-text">
        <h1>Sistem Rekomendasi Daur Ulang Sampah</h1>
        <p>Menggunakan Artificial Intelligence untuk Mendukung Circular Economy</p>
    </div>
</div>
""".replace("{{LOGO_DATA_URI}}", logo_data_uri),
    unsafe_allow_html=True,
)

model, labels = memuat_model_ai()

if model is None:
    st.warning("Model AI belum ditemukan. Latih model terlebih dahulu dengan `python train_model.py`.")

with st.sidebar:
    st.header("Data Sampah")
    input_mode = st.radio(
        "Sumber gambar",
        ["Upload gambar", "Kamera"],
        horizontal=True,
    )

    condition = st.selectbox("Kondisi sampah", list(CONDITION_MULTIPLIER.keys()))
    weight = st.number_input(
        "Berat sampah (kg)",
        min_value=0.1,
        max_value=100.0,
        value=1.0,
        step=0.1,
    )
    override_label = st.selectbox(
        "Koreksi hasil AI (opsional)",
        ["Gunakan hasil AI"] + list(WASTE_DATABASE.keys()),
    )

left_col, right_col = st.columns([1, 1])

with left_col:
    st.subheader("Input Gambar Sampah")
    if input_mode == "Upload gambar":
        image_file = st.file_uploader("Unggah foto sampah", type=["jpg", "jpeg", "png"])
    else:
        st.info("Tips kamera: dekatkan barang, posisikan di tengah, gunakan latar polos, dan hindari banyak objek sekaligus.")
        image_file = st.camera_input("Ambil foto sampah")

    if image_file:
        image = prepare_image(image_file)
        st.image(image, caption="Gambar sampah yang dianalisis", use_column_width=True)
    else:
        image = None
        st.info("Upload atau ambil foto sampah terlebih dahulu.")

with right_col:
    st.subheader("Hasil Analisis")

    if image is None:
        st.write("Hasil rekomendasi akan muncul setelah gambar tersedia.")
    elif model is None:
        st.error("Belum bisa memprediksi karena model AI belum dilatih.")
    else:
        predicted_label, confidence, top_predictions = classify_image_with_scores(model, labels, image)
        final_label = predicted_label if override_label == "Gunakan hasil AI" else override_label
        result = recommendation_for(final_label, condition, weight)

        st.metric("Jenis sampah AI", predicted_label)
        st.metric("Akurasi prediksi", f"{confidence * 100:.1f}%")
        st.metric("Nilai ekonomi", result["nilai_ekonomi_rupiah"])

        if confidence < LOW_CONFIDENCE_THRESHOLD:
            st.warning(
                "AI kurang yakin. Dekatkan barang ke kamera, pastikan objek memenuhi gambar, "
                "dan gunakan koreksi hasil AI jika jenisnya belum sesuai."
            )
        else:
            st.caption("Untuk objek campuran, hasil AI mengikuti material yang paling dominan pada gambar.")

        st.write("**Kemungkinan teratas:**")
        st.table(
            {
                "Jenis": [label for label, _ in top_predictions],
                "Keyakinan": [f"{score * 100:.1f}%" for _, score in top_predictions],
            }
        )

        st.write("**Rekomendasi pengolahan:**")
        st.success(result["rekomendasi_pengolahan"])

        st.write("**Rincian analisis:**")
        st.table(
            {
                "Parameter": [
                    "Jenis akhir",
                    "Kondisi",
                    "Berat",
                    "Potensi daur ulang",
                    "Harga dasar per kg",
                ],
                "Nilai": [
                    result["jenis_sampah"],
                    result["kondisi"],
                    f"{result['berat_kg']:.1f} kg",
                    result["potensi_daur_ulang"],
                    result["harga_dasar_per_kg"],
                ],
            }
        )

        manual_correction = "Tidak" if override_label == "Gunakan hasil AI" else "Ya"
        analysis_record = {
            "Sumber Gambar": input_mode,
            "Jenis AI": predicted_label,
            "Akurasi AI (%)": f"{confidence * 100:.1f}",
            "Jenis Akhir": result["jenis_sampah"],
            "Koreksi Manual": manual_correction,
            "Kondisi": result["kondisi"],
            "Berat (kg)": f"{result['berat_kg']:.1f}",
            "Potensi Daur Ulang": result["potensi_daur_ulang"],
            "Harga Dasar per kg": result["harga_dasar_per_kg"],
            "Nilai Ekonomi": result["nilai_ekonomi_rupiah"],
            "Rekomendasi Pengolahan": result["rekomendasi_pengolahan"],
        }

        if st.button("Simpan hasil ke Database"):
            try:
                save_analysis_record(analysis_record)
                append_analysis_record(analysis_record)
                st.success("Hasil analisis tersimpan ke database MySQL.")
            except MySQLRecordError as exc:
                st.error(str(exc))

        try:
            latest_records = read_latest_mysql_records()
        except MySQLRecordError as exc:
            latest_records = read_latest_records()
            st.warning(f"Riwayat MySQL belum bisa dibaca: {exc}")

        if latest_records:
            st.write("**Riwayat analisis terakhir:**")
            st.table(latest_records)
            if XLSX_PATH.exists():
                with XLSX_PATH.open("rb") as excel_file:
                    st.download_button(
                        "Download Excel",
                        data=excel_file,
                        file_name="riwayat_analisis.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    )

st.markdown("---")

st.subheader("Alur Sistem")
st.markdown(
    """
1. Pengguna upload gambar atau mengambil foto sampah melalui kamera.
2. Gambar diproses dengan OpenCV: resize, noise reduction, dan normalisasi.
3. Model Artificial Intelligence mengidentifikasi jenis sampah.
4. Pengguna mengisi kondisi dan berat sampah.
5. Sistem menghitung nilai ekonomi berdasarkan jenis, kondisi, dan berat.
6. Sistem menampilkan potensi daur ulang dan rekomendasi pengolahan sampah.
"""
)
