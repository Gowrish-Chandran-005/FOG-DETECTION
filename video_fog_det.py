# ------------------------------
# Fog Detection + ESP32 Control (VIDEO + 2s OUTPUT)
# ------------------------------

import cv2
import numpy as np
import serial
import time
from tensorflow.keras.models import load_model

# ---------- Step 1: Serial Connection ----------
try:
    esp = serial.Serial('COM13', 9600, timeout=1)
    time.sleep(2)
    print("ESP32 connected successfully!")
except:
    print("ESP32 not connected. Check COM port.")
    esp = None

# ---------- Step 2: Load Model ----------
model_path = r"D:\MICRO\fog_binary_model.h5"
model = load_model(model_path)
print("Model loaded successfully!")

# ---------- Step 3: Load Video ----------
video_path = r"D:\MICRO\dense fog\6.mp4"   # Change if needed
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# ---------- Step 4: Initialize ----------
prev_signal = None
last_print_time = time.time()

# ---------- Step 5: Loop ----------
while True:
    ret, frame = cap.read()

    if not ret:
        print("Video ended.")
        break

    # ---------- Step 6: Preprocess ----------
    frame_resized = cv2.resize(frame, (128, 128))
    frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
    frame_normalized = frame_rgb / 255.0
    frame_input = np.expand_dims(frame_normalized, axis=0)

    # ---------- Step 7: Prediction ----------
    prediction = model.predict(frame_input, verbose=0)[0][0]

    # ---------- Step 8: Decision ----------
    if prediction >= 0.5:
        fog_status = "Fog Detected 🚫"
        signal = b'1'
        color = (0, 0, 255)
    else:
        fog_status = "Clear ✅"
        signal = b'0'
        color = (0, 255, 0)

    # ---------- Step 9: Send to ESP32 ----------
    if esp is not None and signal != prev_signal:
        esp.write(signal)
        prev_signal = signal

    # ---------- Step 10: PRINT EVERY 2 SECONDS ----------
    current_time = time.time()
    if current_time - last_print_time >= 2:
        confidence = prediction * 100
        print(f"[{time.strftime('%H:%M:%S')}] {fog_status} | Confidence: {confidence:.2f}%")
        last_print_time = current_time

    # ---------- Step 11: Display ----------
    cv2.putText(frame, f"{fog_status}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Fog Detection (Video)", frame)

    # ---------- Step 12: Exit ----------
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

# ---------- Step 13: Cleanup ----------
cap.release()
cv2.destroyAllWindows()

if esp is not None:
    esp.close()

print("System closed successfully!")