import streamlit as st
import requests
from PIL import Image
import io

st.title("DogVision - Demo")
uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    img_bytes = uploaded.read()
    st.image(img_bytes, caption="Uploaded image", use_column_width=True)
    if st.button("Predict"):
        files = {"file": (uploaded.name, img_bytes, uploaded.type)}
        try:
            resp = requests.post("http://localhost:8000/predict", files=files)
            resp.raise_for_status()
            data = resp.json()
            st.write("Top predictions:")
            for p in data.get("predictions", []):
                st.write(f"{p['breed']}: {p['score']:.4f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
