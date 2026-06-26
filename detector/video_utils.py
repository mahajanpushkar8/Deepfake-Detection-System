import cv2
import numpy as np
import os
from keras.models import load_model
from django.conf import settings


# ================= MODEL PATH =================
MODEL_PATH = os.path.join(
    settings.BASE_DIR,
    "detector",
    "video_model",
    "fake_event.h5"
)

print("MODEL PATH:", MODEL_PATH)
print("MODEL EXISTS:", os.path.exists(MODEL_PATH))


# ================= LOAD MODEL =================
model = load_model(MODEL_PATH)

IMG_SIZE = 64


# ================= VIDEO PREDICTION (LEVEL 1 OPTIMIZED) =================
def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)

    fps = int(cap.get(cv2.CAP_PROP_FPS))  # frames per second
    frame_count = 0

    fake_frames = 0
    total_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 🔥 LEVEL-1 OPTIMIZATION: process 1 frame per second
        if frame_count % fps != 0:
            frame_count += 1
            continue

        # Resize frame
        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

        # Convert to grayscale
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Reshape for CNN
        frame = frame.reshape(1, IMG_SIZE, IMG_SIZE, 1)
        frame = frame.astype("float32") / 255.0

        # Predict
        prediction = model.predict(frame, verbose=0)

        # Fake / Real logic
        if prediction[0][0] < 0.5:
            fake_frames += 1

        total_frames += 1
        frame_count += 1

    cap.release()

    if total_frames == 0:
        return "Invalid Video"

    fake_ratio = fake_frames / total_frames

    if fake_ratio > 0.3:
        return "FAKE VIDEO"
    else:
        return "REAL VIDEO"
