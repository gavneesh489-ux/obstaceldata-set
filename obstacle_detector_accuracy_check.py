"""
Obstacle Detection Assistant - Accuracy Checker Version
Tests your model against multiple classes and reports real accuracy.

SETUP:
Organize your test_images folder like this:
    test_images/
        chair/
            img1.jpg
            img2.jpg
        pothole/
            img1.jpg
            img2.jpg
        stairs/
            img1.jpg
        ... (one subfolder per class you want to test)

The subfolder name = the correct/expected answer.
This script will predict each image and tell you if it matched.

BEFORE RUNNING:
Make sure this file is in the SAME folder as model.savedmodel and labels.txt
"""

import numpy as np
import tensorflow as tf
import pyttsx3
import os
from PIL import Image
from collections import defaultdict

# ---------- SETTINGS ----------
MODEL_PATH = "model.savedmodel"
LABELS_PATH = "labels.txt"
TEST_IMAGES_FOLDER = "test_images"
IMG_SIZE = (224, 224)
SPEAK_RESULTS = False  # set to True if you want it to speak each result out loud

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

# ---------- OPTIONAL TEXT-TO-SPEECH ----------
if SPEAK_RESULTS:
    engine = pyttsx3.init()
    engine.setProperty("rate", 170)

def speak(text):
    if SPEAK_RESULTS:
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
    predicted_label = labels[top_index]

    return predicted_label, confidence

# ---------- MAIN ----------
if not os.path.exists(TEST_IMAGES_FOLDER):
    os.makedirs(TEST_IMAGES_FOLDER)
    print(f"Created '{TEST_IMAGES_FOLDER}' folder. Add subfolders per class (e.g. test_images/chair/) with images, then rerun.")
    exit()

class_folders = [f for f in os.listdir(TEST_IMAGES_FOLDER)
                  if os.path.isdir(os.path.join(TEST_IMAGES_FOLDER, f))]

if not class_folders:
    print(f"No class subfolders found in '{TEST_IMAGES_FOLDER}'.")
    print("Organize it like: test_images/chair/img1.jpg, test_images/pothole/img1.jpg, etc.")
    exit()

print(f"Found {len(class_folders)} class folder(s): {class_folders}\n")
print("=" * 60)

total_correct = 0
total_images = 0
per_class_stats = defaultdict(lambda: {"correct": 0, "total": 0})
confusion_log = []  # track what gets confused with what

for true_class in class_folders:
    class_path = os.path.join(TEST_IMAGES_FOLDER, true_class)
    image_files = [f for f in os.listdir(class_path)
                   if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    if not image_files:
        continue

    print(f"\nTesting class: '{true_class}' ({len(image_files)} images)")

    for filename in image_files:
        path = os.path.join(class_path, filename)
        predicted_label, confidence = predict_image(path)

        is_correct = predicted_label.lower() == true_class.lower()
        total_images += 1
        per_class_stats[true_class]["total"] += 1

        if is_correct:
            total_correct += 1
            per_class_stats[true_class]["correct"] += 1
            status = "OK"
        else:
            status = "WRONG"
            confusion_log.append((true_class, predicted_label, filename))

        print(f"  [{status}] {filename} -> predicted '{predicted_label}' ({confidence*100:.1f}%)")
        speak(predicted_label)

# ---------- SUMMARY ----------
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

if total_images > 0:
    overall_accuracy = (total_correct / total_images) * 100
    print(f"\nOverall accuracy: {total_correct}/{total_images} = {overall_accuracy:.1f}%\n")

    print("Per-class breakdown:")
    for class_name, stats in per_class_stats.items():
        acc = (stats["correct"] / stats["total"]) * 100 if stats["total"] > 0 else 0
        print(f"  {class_name}: {stats['correct']}/{stats['total']} = {acc:.1f}%")

    if confusion_log:
        print("\nMisclassifications (true -> predicted):")
        for true_class, predicted, filename in confusion_log:
            print(f"  {true_class} -> {predicted}  ({filename})")
else:
    print("No images were tested.")

print("\nDone.")
