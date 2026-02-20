import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import urllib.request
import os

# ------------------------
# 1. Page config
# ------------------------
st.set_page_config(page_title="Helmet Detection AI", page_icon="⛑️", layout="centered")

# ------------------------
# 2. Download model if not exists
# ------------------------
MODEL_URL = "https://huggingface.co/ShumasChohan/Helmet-Detection/resolve/main/Helmetbest.pt"
MODEL_PATH = "Helmetbest.pt"

if not os.path.exists(MODEL_PATH):
    with st.spinner("Downloading model..."):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        st.success("Model downloaded!")

# ------------------------
# 3. Load YOLO model
# ------------------------
@st.cache_resource
def load_yolo_model(path):
    model = YOLO(path)
    model.to("cpu")  # Force CPU (Streamlit Cloud doesn't have GPU)
    return model

model = load_yolo_model(MODEL_PATH)

# ------------------------
# 4. UI
# ------------------------
st.title("HELMET Detection System")
st.write("Upload an image to detect if a HELMET is being worn.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "JPG", "JPEG"])

if uploaded_file:
    # Convert uploaded file to RGB numpy array
    image_pil = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image_pil)

    col1, col2 = st.columns(2)

    with col1:
        st.info("Original Image")
        st.image(image_pil, use_column_width=True)

    if st.button("Run HELMET Detection"):
        with st.spinner("Analyzing image..."):
            # Predict on CPU
            results = model.predict(source=image_np, device="cpu", imgsz=640)

            # YOLO plot returns RGB already
            res_plotted = results[0].plot()

            with col2:
                st.success("Detection Result")
                st.image(res_plotted, use_column_width=True)

            # Get detected objects
            detections = results[0].boxes

            if len(detections) > 0:
                detected_names = [model.names[int(cls)] for cls in detections.cls]
                st.write("Detected Objects:", detected_names)

                if any("helmet" in name.lower() for name in detected_names):
                    st.success("### ✅ Prediction: HELMET Detected")
                else:
                    st.error("### ❌ Prediction: No HELMET Detected")
            else:
                st.error("### ❌ Prediction: No HELMET Detected")

            st.metric("Total Objects Found", len(detections))
