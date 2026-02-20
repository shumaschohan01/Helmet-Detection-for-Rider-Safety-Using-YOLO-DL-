import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np

st.set_page_config(page_title="HELMET Detection AI", page_icon="⛑️", layout="centered")

@st.cache_resource
def load_yolo_model():
    return YOLO("Helmetbest (1).pt")
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2

import numpy as np
import urllib.request
import os

# ------------------------
# 1. Page config
# ------------------------
st.set_page_config(page_title="Object Detection AI", page_icon="⛑️", layout="centered")

# ------------------------
# 2. Download model
# ------------------------
MODEL_URL = "https://huggingface.co/ShumasChohan/Helmet-Detection/resolve/main/Helmetbest.pt"
MODEL_PATH = "Helmetbest (1).pt"

if not os.path.exists(MODEL_PATH):
    with st.spinner("Downloading model..."):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        st.success("Model downloaded!")

# ------------------------
# 3. Load YOLO model
# ------------------------
@st.cache_resource
def load_yolo_model(path):
    return YOLO(path)

model = load_yolo_model(MODEL_PATH)

st.title("HELMET Detection System")
st.write("Upload an image to detect if a HELMET is being worn.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "JPG", "JPEG"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image_np = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.info("Original Image")
        st.image(image, use_column_width=True)

    if st.button('Run HELMET Detection'):
        with st.spinner('Analyzing image...'):
            results = model.predict(source=image_np)

            res_plotted = results[0].plot()
            res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)

            with col2:
                st.success("Detection Result")
                st.image(res_rgb, use_column_width=True)

            detections = results[0].boxes

            if len(detections) > 0:
                detected_names = [model.names[int(cls)] for cls in detections.cls]

                if any("helmet" in name.lower() for name in detected_names):
                    st.success("### ✅ Prediction: HELMET Detected")
                else:
                    st.error("### ❌ Prediction: No HELMET Detected")
            else:
                st.error("### ❌ Prediction: No HELMET Detected")

            st.metric("Total Objects Found", len(detections))

# ✅ LOAD MODEL HERE
model = load_yolo_model()

st.title("HELMET Detection System")
st.write("Upload an image to detect if a HELMET is being worn.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "JPG", "JPEG"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image_np = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.info("Original Image")
        st.image(image, use_column_width=True)

    if st.button('Run HELMET Detection'):
        with st.spinner('Analyzing image...'):
            results = model.predict(source=image_np)

            res_plotted = results[0].plot()
            res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)

            with col2:
                st.success("Detection Result")
                st.image(res_rgb, use_column_width=True)

            detections = results[0].boxes

            if len(detections) > 0:
                detected_names = [model.names[int(cls)] for cls in detections.cls]

                if any("helmet" in name.lower() for name in detected_names):
                    st.success("### ✅ Prediction: HELMET Detected")
                else:
                    st.error("### ❌ Prediction: No HELMET Detected")
            else:
                st.error("### ❌ Prediction: No HELMET Detected")

            st.metric("Total Objects Found", len(detections))
