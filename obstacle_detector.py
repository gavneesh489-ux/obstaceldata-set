"""
Obstacle Detection Assistant - Prototype
Uses your webcam + trained TensorFlow model to detect obstacles
and speaks the result out loud for visually impaired users.

BEFORE RUNNING:
1. Make sure this file is in the SAME folder as your model files
   (saved_model.pb, variables/ folder, labels.txt)
2. Run this first in Command Prompt/Terminal (in this folder):
   pip install opencv-python tensorflow pyttsx3 numpy
"""

import cv2
import numpy as np
import tensorflow as tf
import pyttsx3
import time
import os

# ---------- SETTINGS ----------
MODEL_PATH = "."  # folder containing saved_model.pb (usually the current folder)
LABELS_PATH = "labels.txt"
CONFIDENCE_THRESHOLD = 0.60   # lower = more alerts, higher = fewer but more certain
COOLDOWN_SECONDS = 3          # don't repeat the same alert faster than this
IMG_SIZE = (224, 224)         # Teachable Machine models expect 224x224 input

# ---------- LOAD LABELS ----------
if not os.path.exists(LABELS_PATH):
    raise FileNotFoundError(f"Couldn't find {LABELS_PATH}. Make sure it's in this folder.")

with open(LABELS_PATH, "r") as f:
    labels = [line.strip().split(" ", 1)[-1] for line in f.readlines()]

print("Loaded classes:", labels)

# ---------- LOAD MODEL ----------
print("Loading model... (this can take a moment)")
model = tf.saved_model.load(MODEL_PATH)
infer = model.signatures["serving_default"]
print("Model loaded successfully.")

# ---------- SETUP TEXT-TO-SPEECH ----------
engine = pyttsx3.init()
engine.setProperty("rate", 170)  # speaking speed

def speak(text):
    engine.say(text)
    engine.runAndWait()

# ---------- SETUP CAMERA ----------
cap = cv2.VideoCapture(0)  # 0 = default webcam
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check if another app is using it.")

print("Starting detection. Press 'q' in the video window to quit.")

last_alert_time = 0
last_alert_label = None

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from webcam.")
        break

    # Preprocess frame for the model
    img = cv2.resize(frame, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    input_tensor = tf.constant(img)

    # Run prediction
    output = infer(input_tensor)
    # Teachable Machine's output key is usually "sequential" or similar; grab first output
    output_key = list(output.keys())[0]
    predictions = output[output_key].numpy()[0]

    top_index = int(np.argmax(predictions))
    confidence = float(predictions[top_index])
    label = labels[top_index]

    # Show live feed with prediction overlay
    display_text = f"{label}: {confidence*100:.1f}%"
    cv2.putText(frame, display_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2)
    cv2.imshow("Obstacle Detector - press q to quit", frame)

    # Speak alert if confident enough and not repeating too fast
    current_time = time.time()
    if confidence >= CONFIDENCE_THRESHOLD:
        if label != last_alert_label or (current_time - last_alert_time) > COOLDOWN_SECONDS:
            print(f"ALERT: {label} ({confidence*100:.1f}%)")
            speak(label)
            last_alert_time = current_time
            last_alert_label = label

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
