import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# ---------------------------------------------------
# 1. Cargar el modelo entrenado
# ---------------------------------------------------

# Ruta CORRECTA desde /src hacia /models
MODEL_PATH = "../models/cats_vs_dogs_model.h5"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"No se encontró el modelo en: {MODEL_PATH}")
        st.stop()
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

model = load_model()

# ---------------------------------------------------
# 2. Preprocesamiento
# ---------------------------------------------------
IMG_SIZE = 150

def preprocess_image(image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# ---------------------------------------------------
# 3. Interfaz Streamlit
# ---------------------------------------------------
st.title("🐱🐶 Clasificador de Gatos y Perros")
st.write("Sube una imagen y el modelo la clasificará.")

uploaded_file = st.file_uploader("Sube una imagen", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Imagen subida", use_column_width=True)

    if st.button("Clasificar"):
        st.write("Clasificando...")
        img = preprocess_image(image)
        prediction = model.predict(img)[0][0]

        if prediction > 0.5:
            label = "🐶 **Perro**"
            conf = prediction
        else:
            label = "🐱 **Gato**"
            conf = 1 - prediction

        st.subheader(f"Resultado: {label}")
        st.write(f"Confianza: {conf:.2%}")
