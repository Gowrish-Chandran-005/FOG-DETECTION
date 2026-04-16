import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

st.set_page_config(page_title="Fog Detection AI", layout="centered")

st.title("🌫 Fog Detection AI System")
st.write("Live camera detection + Image upload prediction")

# Load model (keep model in same folder ideally)
model = load_model(r"D:\MICRO\fog_binary_model.h5")

# -----------------------------
# Image Preprocessing Function
# -----------------------------
def preprocess_image(image):
    img = np.array(image)
    img = cv2.resize(img, (128, 128))  # Match training size
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# -----------------------------
# Sidebar Selection
# -----------------------------
mode = st.sidebar.radio("Choose Mode", ["📷 Live Camera", "🖼 Upload Image"])

# ==================================================
# 🖼 IMAGE UPLOAD MODE
# ==================================================
if mode == "🖼 Upload Image":

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)

        processed = preprocess_image(image)
        prediction = model.predict(processed)[0][0]

        st.subheader("Prediction Result")

        if prediction >= 0.5:
            st.error("⚠ Fog Detected")
        else:
            st.success("✅ Clear Weather")

        st.write(f"Confidence Score: {prediction:.2f}")

# ==================================================
# 📷 LIVE CAMERA MODE
# ==================================================
elif mode == "📷 Live Camera":

    run = st.checkbox("Start Live Camera")

    FRAME_WINDOW = st.image([])
    cap = cv2.VideoCapture(0)

    if run:
        st.success("Camera Started")

        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to access camera.")
                break

            # Preprocess
            frame_resized = cv2.resize(frame, (128, 128))
            frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            frame_normalized = frame_rgb / 255.0
            frame_input = np.expand_dims(frame_normalized, axis=0)

            prediction = model.predict(frame_input)[0][0]
            fog_status = "⚠ Fog Detected" if prediction >= 0.5 else "✅ Clear"

            color = (0, 0, 255) if prediction >= 0.5 else (0, 255, 0)

            cv2.putText(frame, fog_status, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            FRAME_WINDOW.image(frame)

    else:
        cap.release()
        st.info("Camera stopped.")