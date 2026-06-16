import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import streamlit as st
import numpy as np
import os
import requests
import gdown
import tensorflow as tf
from tf_keras.models import load_model as keras_load_model
from PIL import Image
from io import BytesIO

CLASS_NAMES = ['biotite', 'bornite', 'chrysocolla', 'malachite', 'muscovite', 'pyrite', 'quartz']
IMG_SIZE = 224

@st.cache_resource
def load_model():
    model_path = 'model_xception.h5'
    if not os.path.exists(model_path):
        with st.spinner("Downloading model from Google Drive..."):
            file_id = "1Z7TFvDdr6aPFYYRdsMQEBclQC5fyhe-O"
            url = f"https://drive.google.com/file/d/{file_id}/view?usp=sharing"
            gdown.download(url, model_path, quiet=False, fuzzy=True)
    return keras_load_model(model_path, compile=False)

model = load_model()

def run():
    def prediction(img: Image.Image):
        img_resized = img.resize((IMG_SIZE, IMG_SIZE))
        x = tf.keras.utils.img_to_array(img_resized) / 255.0
        x = np.expand_dims(x, axis=0)
        proba = model.predict(x, batch_size=1, verbose=0)[0]
        pred_idx = np.argmax(proba)
        return CLASS_NAMES[pred_idx], float(proba[pred_idx]) * 100, proba

    if "img" not in st.session_state:
        st.session_state.img = None
    if "result" not in st.session_state:
        st.session_state.result = None

    st.markdown("## 💎 Mineral Image Classifier")
    st.caption("Identify minerals from images using deep learning (Xception)")
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        uploaded_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            st.session_state.img = Image.open(uploaded_file).convert('RGB')
            st.session_state.result = None

    with col2:
        img_url = st.text_input("Or paste image URL")
        if st.button("Predict from URL", use_container_width=True):
            try:
                response = requests.get(img_url, timeout=10)
                st.session_state.img = Image.open(BytesIO(response.content)).convert('RGB')
                st.session_state.result = None
            except Exception as e:
                st.error(f"Gagal mengambil gambar: {e}")

    if st.session_state.img is not None:
        st.divider()

        if st.session_state.result is None:
            with st.spinner("Analyzing..."):
                st.session_state.result = prediction(st.session_state.img)

        label, confidence, proba = st.session_state.result

        col_img, col_result = st.columns([1, 1])

        with col_img:
            st.image(st.session_state.img, caption="Input image", use_column_width=True)

        with col_result:
            st.metric(label="Predicted class", value=label.capitalize())

            st.markdown(
                f"<span style='background:#E1F5EE;color:#085041;padding:4px 12px;"
                f"border-radius:999px;font-size:13px'>Confidence: {confidence:.1f}%</span>",
                unsafe_allow_html=True
            )

            st.markdown("**All class probabilities**")

            for i in np.argsort(proba)[::-1]:
                pct = float(proba[i]) * 100
                bar_color = "#1D9E75" if i == np.argmax(proba) else "#AFA9EC"
                st.markdown(
                    f"""
                    <div style='margin-bottom:6px'>
                    <div style='display:flex;justify-content:space-between;font-size:12px;
                                color:var(--text-color);margin-bottom:2px'>
                        <span>{CLASS_NAMES[i]}</span><span>{pct:.1f}%</span>
                    </div>
                    <div style='background:#eee;border-radius:999px;height:6px'>
                        <div style='width:{pct:.1f}%;background:{bar_color};
                                    border-radius:999px;height:6px'></div>
                    </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )