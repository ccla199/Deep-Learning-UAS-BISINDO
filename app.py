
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

st.info(
    "Posisikan tangan di tengah kamera, "
    "pastikan bentuk jari terlihat jelas dan pencahayaan cukup."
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

    # Resize sesuai ukuran input model
    gambar = gambar.resize(IMG_SIZE)

    array_gambar = np.array(
        gambar,
        dtype="float32"
    )

    array_gambar = np.expand_dims(
        array_gambar,
        axis=0
    )

    # Prediksi EfficientNetB0
    probabilitas = model.predict(
        array_gambar,
        verbose=0
    )[0]

    indeks = np.argmax(probabilitas)

    hasil = KELAS[indeks]
    confidence = probabilitas[indeks] * 100

    # Mengambil 5 prediksi tertinggi
    top_5 = np.argsort(probabilitas)[-5:][::-1]

    return gambar, hasil, confidence, probabilitas, top_5

# ==============================
# TAMPILAN HASIL
# ==============================
def tampilkan_hasil(file_gambar):

    if file_gambar is not None:

        try:
            with st.spinner("Sedang mengenali huruf..."):

                gambar, hasil, confidence, probabilitas, top_5 = prediksi_gambar(
                    file_gambar
                )

            st.image(
                gambar,
                caption="Gambar yang diproses",
                width=300
            )

            st.subheader("Hasil Prediksi")

            st.success(
                f"Huruf BISINDO: {hasil}"
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

            # ==============================
            # 5 PREDIKSI TERATAS
            # ==============================
            with st.expander("Lihat 5 prediksi teratas"):

                for i in top_5:
                    st.write(
                        f"Huruf {KELAS[i]}: "
                        f"{probabilitas[i] * 100:.2f}%"
                    )

            if confidence < 60:
                st.warning(
                    "Model kurang yakin dengan hasil prediksi. "
                    "Coba gunakan foto dengan posisi tangan "
                    "dan pencahayaan yang lebih jelas."
                )

        except Exception as e:
            st.error(
                f"Terjadi kesalahan saat memproses gambar: {e}"
            )

# ==============================
# PILIH CARA MEMASUKKAN GAMBAR
# ==============================
tab1, tab2 = st.tabs([
    "📁 Upload Gambar",
    "📷 Ambil Foto"
])

# ==============================
# TAB UPLOAD GAMBAR
# ==============================
with tab1:

    st.subheader("Upload Gambar")

    file_gambar = st.file_uploader(
        "Pilih gambar alfabet BISINDO",
        type=["jpg", "jpeg", "png"]
    )

    tampilkan_hasil(file_gambar)

# ==============================
# TAB KAMERA
# ==============================
with tab2:

    st.subheader("Ambil Foto Langsung")

    foto_kamera = st.camera_input(
        "Arahkan kamera ke bentuk tangan alfabet BISINDO"
    )

    tampilkan_hasil(foto_kamera)

# ==============================
# INFORMASI APLIKASI
# ==============================
st.divider()

st.caption(
    "Model klasifikasi: EfficientNetB0 | "
    "Kelas alfabet: A-Z | "
    "BISINDO"
)
