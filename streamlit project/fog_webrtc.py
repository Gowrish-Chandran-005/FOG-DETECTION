import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av

st.set_page_config(page_title="Fog Detection WebRTC", layout="centered")

st.title("🌫 Live Fog Detection (WebRTC Version)")

# Load model
model = load_model(r"D:\MICRO\fog_binary_model.h5")

# Preprocess function
def preprocess(frame):
    img = cv2.resize(frame, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# Video Processor Class
class FogDetector(VideoProcessorBase):
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        processed = preprocess(img)
        prediction = model.predict(processed)[0][0]

        if prediction >= 0.5:
            label = "⚠ FOG DETECTED"
            color = (0, 0, 255)
        else:
            label = "✅ CLEAR"
            color = (0, 255, 0)

        cv2.putText(img, label, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# Start WebRTC
webrtc_streamer(
    key="fog-detection",
    video_processor_factory=FogDetector
)