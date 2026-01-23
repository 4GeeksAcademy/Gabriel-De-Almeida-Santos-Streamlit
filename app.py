from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
st.set_page_config(page_title="Clasificador Gatos vs Perros", page_icon="🐱")

IMG_SIZE = 150

# Ruta robusta: relativa a ESTE archivo (funciona en local y en Render)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "cats_vs_dogs_model.h5"


# ---------------------------------------------------------------------
# Load model (cacheado)
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Cargando modelo...")
def load_model(model_path: Path) -> tf.keras.Model:
    """
    Carga el modelo Keras desde disco.

    Args:
        model_path: Ruta al archivo .h5

    Returns:
        Modelo tf.keras.Model ya cargado.
    """
    if not model_path.exists():
        st.error(f"No se encontró el modelo en: {model_path}")
        st.info("Comprueba que existe en el repo: models/cats_vs_dogs_model.h5")
        st.stop()

    return tf.keras.models.load_model(model_path)


model = load_model(MODEL_PATH)


# ---------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------
def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Prepara la imagen para el modelo:
    - RGB
    - Resize a 150x150
    - Normaliza a [0,1]
    - Añade batch dimension

    Returns:
        np.ndarray con shape (1, 150, 150, 3)
    """
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


# ---------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------
st.title("🐱🐶 Clasificador de Gatos y Perros")
st.write("Sube una imagen y el modelo la clasificará.")

uploaded_file = st.file_uploader("Sube una imagen", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Imagen subida", use_container_width=True)

    if st.button("Clasificar", type="primary"):
        with st.spinner("Clasificando..."):
            img = preprocess_image(image)
            pred = float(model.predict(img, verbose=0)[0][0])

        # Asumiendo salida sigmoide: 1=perro, 0=gato (como lo tienes)
        if pred > 0.5:
            label = "🐶 **Perro**"
            conf = pred
        else:
            label = "🐱 **Gato**"
            conf = 1 - pred

        st.subheader(f"Resultado: {label}")
        st.write(f"Confianza: **{conf:.2%}**")

st.caption("Nota: La “confianza” es la probabilidad estimada del modelo (no una garantía).")
