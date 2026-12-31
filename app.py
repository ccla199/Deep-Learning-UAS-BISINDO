
import streamlit as st
import numpy as np
import json
import tensorflow as tf
from PIL import Image, ImageOps

# ==============================
# KONFIGURASI HALAMAN
# ==============================
st.set_page_config(
    page_title="Klasifikasi Alfabet BISINDO",
    page_icon="🤟",
    layout="centered"
)

st.title("🤟 Klasifikasi Alfabet BISINDO")
st.write(
    "Aplikasi pengenalan alfabet BISINDO "
    "menggunakan model EfficientNetB0."
)

# ==============================
# INFORMASI MODEL
# ==============================
with open("info_model.json", "r") as file:
    info_model = json.load(file)

KELAS = info_model["kelas"]
IMG_SIZE = tuple(info_model["img_size"])

# ==============================
# MEMUAT MODEL
# ==============================
@st.cache_resource
def muat_model():
    return tf.keras.models.load_model(
        "model_efficientnet_bisindo.keras"
    )

model = muat_model()

# ==============================
# FUNGSI PREDIKSI
# ==============================
def prediksi_gambar(file_gambar):
    gambar = Image.open(file_gambar)
    gambar = ImageOps.exif_transpose(gambar)
    gambar = gambar.convert("RGB")
    gambar = gambar.resize(IMG_SIZE)

    array_gambar = np.array(
        gambar, dtype="float32"
    )

    array_gambar = np.expand_dims(
        array_gambar, axis=0
    )

    probabilitas = model.predict(
        array_gambar, verbose=0
    )[0]

    indeks = np.argmax(probabilitas)
    hasil = KELAS[indeks]
    confidence = probabilitas[indeks] * 100

    return gambar, hasil, confidence

# ==============================
# TAMPILAN HASIL
# ==============================
def tampilkan_hasil(file_gambar):
    if file_gambar is not None:
        with st.spinner("Sedang mengenali huruf..."):
            gambar, hasil, confidence = prediksi_gambar(
                file_gambar
            )

        st.image(
            gambar,
            caption="Gambar yang diproses",
            width=300
        )

        st.subheader("Hasil Prediksi")

        st.success(f"Huruf BISINDO: {hasil}")

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

# ==============================
# PILIH CARA MEMASUKKAN GAMBAR
# ==============================
tab1, tab2 = st.tabs([
    "📁 Upload Gambar",
    "📷 Ambil Foto"
])

with tab1:
    st.subheader("Upload Gambar")
    file_gambar = st.file_uploader(
        "Pilih gambar alfabet BISINDO",
        type=["jpg", "jpeg", "png"]
    )

    tampilkan_hasil(file_gambar)

with tab2:
    st.subheader("Ambil Foto Langsung")
    foto_kamera = st.camera_input(
        "Arahkan kamera ke bentuk tangan alfabet BISINDO"
    )

    tampilkan_hasil(foto_kamera)
