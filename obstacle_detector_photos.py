"""
Obstacle Detection Assistant - Photo Testing Version
Tests your trained model on saved image files (no webcam needed).

BEFORE RUNNING:
1. Make sure this file is in the SAME folder as your model files
   (model.savedmodel folder, labels.txt)
2. Put some test images in a subfolder called "test_images"
   (you can copy a few from your Kaggle dataset)
3. Run: py -3.11 -m pip install tensorflow pyttsx3 numpy pillow
"""

import numpy as np
import tensorflow as tf
import pyttsx3
import os
from PIL import Image

# ---------- SETTINGS ----------
MODEL_PATH = "model.savedmodel"   # folder containing saved_model.pb
LABELS_PATH = "labels.txt"
TEST_IMAGES_FOLDER = "test_images"  # put a few test photos in here
IMG_SIZE = (224, 224)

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
print("Model loaded successfully.\n")

# ---------- SETUP TEXT-TO-SPEECH ----------
engine = pyttsx3.init()
engine.setProperty("rate", 170)

def speak(text):
    engine.say(text)
    engine.runAndWait()

# ---------- PREDICT ON ONE IMAGE ----------
def predict_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img).astype(np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    input_tensor = tf.constant(img_array)

    output = infer(input_tensor)
    output_key = list(output.keys())[0]
    predictions = output[output_key].numpy()[0]

    top_index = int(np.argmax(predictions))
    confidence = float(predictions[top_index])
    label = labels[top_index]

    return label, confidence

# ---------- MAIN ----------
if not os.path.exists(TEST_IMAGES_FOLDER):
    os.makedirs(TEST_IMAGES_FOLDER)
    print(f"Created '{TEST_IMAGES_FOLDER}' folder. Please put some test images inside it and run this script again.")
    exit()

image_files = [f for f in os.listdir(TEST_IMAGES_FOLDER)
               if f.lower().endswith((".jpg", ".jpeg", ".png"))]

if not image_files:
    print(f"No images found in '{TEST_IMAGES_FOLDER}'. Please add some .jpg/.png files there.")
    exit()

print(f"Found {len(image_files)} test image(s).\n")

for filename in image_files:
    path = os.path.join(TEST_IMAGES_FOLDER, filename)
    label, confidence = predict_image(path)
    result_text = f"{filename} -> {label} ({confidence*100:.1f}% confidence)"
    print(result_text)
    speak(f"{label}")

print("\nDone testing all images.")
