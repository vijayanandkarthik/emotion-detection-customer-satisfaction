"""
============================================================
STEP 7: realtime_face_emotion.py
Real-time facial emotion detection using webcam + OpenCV
============================================================

Run: python step7_realtime_face_emotion.py
Press 'q' to quit | 's' to save a screenshot
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque
import time

# ─── CONFIG ──────────────────────────────────────────────
MODEL_PATH     = "models/emotion_cnn_best.h5"
HAAR_CASCADE   = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Emotion → Satisfaction Level mapping
SATISFACTION_MAP = {
    'Happy'   : ('SATISFIED',    (0, 200, 0)),     # Green
    'Surprise': ('SATISFIED',    (0, 180, 50)),
    'Neutral' : ('AVERAGE',      (0, 165, 255)),    # Orange
    'Sad'     : ('DISSATISFIED', (0, 0, 220)),      # Red
    'Fear'    : ('DISSATISFIED', (0, 0, 200)),
    'Angry'   : ('DISSATISFIED', (0, 0, 255)),
    'Disgust' : ('DISSATISFIED', (20, 20, 180)),
}

# Bounding box color per emotion
EMOTION_COLORS = {
    'Happy'   : (0, 255, 0),
    'Surprise': (0, 255, 200),
    'Neutral' : (200, 200, 200),
    'Sad'     : (200, 100, 0),
    'Fear'    : (180, 0, 180),
    'Angry'   : (0, 0, 255),
    'Disgust' : (0, 100, 200),
}

# Smooth prediction over last N frames
SMOOTHING_WINDOW = 8


def preprocess_face(face_roi):
    """Convert a face ROI to the format expected by the CNN."""
    face = cv2.resize(face_roi, (48, 48))
    face = face.astype("float32") / 255.0
    face = np.expand_dims(face, axis=-1)   # Add channel dim → (48,48,1)
    face = np.expand_dims(face, axis=0)    # Add batch dim  → (1,48,48,1)
    return face


def draw_probability_bars(frame, predictions, x, y):
    """Draw a mini bar chart of emotion probabilities on the frame."""
    bar_width = 100
    bar_height = 8
    gap = 12
    for i, (emotion, prob) in enumerate(zip(EMOTIONS, predictions)):
        filled = int(prob * bar_width)
        bar_x = x
        bar_y = y + i * gap
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
                      (50, 50, 50), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_height),
                      EMOTION_COLORS.get(emotion, (200, 200, 200)), -1)
        cv2.putText(frame, f"{emotion[:3]} {prob*100:.0f}%",
                    (bar_x + bar_width + 5, bar_y + bar_height),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (220, 220, 220), 1)


def run_realtime_detection():
    print("Loading model...")
    model = load_model(MODEL_PATH)
    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE)

    print("Starting webcam (press 'q' to quit, 's' to screenshot)...")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    emotion_history   = deque(maxlen=SMOOTHING_WINDOW)
    screenshot_count  = 0
    fps_start         = time.time()
    frame_count       = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── Detect faces ──────────────────────────────────
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(48, 48)
        )

        overlay = frame.copy()

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]

            # Predict emotion
            face_input   = preprocess_face(face_roi)
            predictions  = model.predict(face_input, verbose=0)[0]
            emotion_history.append(predictions)

            # Smooth by averaging recent frames
            avg_preds    = np.mean(emotion_history, axis=0)
            emotion_idx  = np.argmax(avg_preds)
            emotion_name = EMOTIONS[emotion_idx]
            confidence   = avg_preds[emotion_idx] * 100

            # Satisfaction mapping
            satisfaction, sat_color = SATISFACTION_MAP[emotion_name]

            # Bounding box
            box_color = EMOTION_COLORS.get(emotion_name, (200, 200, 200))
            cv2.rectangle(frame, (x, y), (x+w, y+h), box_color, 2)

            # Emotion label above box
            label = f"{emotion_name} ({confidence:.0f}%)"
            cv2.rectangle(frame, (x, y-30), (x + len(label)*12, y), box_color, -1)
            cv2.putText(frame, label, (x+4, y-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            # Satisfaction below box
            cv2.rectangle(frame, (x, y+h), (x+w, y+h+28), sat_color, -1)
            cv2.putText(frame, satisfaction, (x+4, y+h+20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Probability bars on the right side of each face
            draw_probability_bars(frame, avg_preds, x + w + 8, y)

        # ── HUD overlay ───────────────────────────────────
        elapsed = time.time() - fps_start
        fps = frame_count / elapsed if elapsed > 0 else 0

        cv2.rectangle(frame, (0, 0), (270, 60), (20, 20, 20), -1)
        cv2.putText(frame, "Emotion Detection System", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1)
        cv2.putText(frame, f"FPS: {fps:.1f}  |  Faces: {len(faces)}", (8, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Emotion Detection — Customer Satisfaction", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            screenshot_count += 1
            fname = f"outputs/screenshot_{screenshot_count:03d}.png"
            cv2.imwrite(fname, frame)
            print(f"Screenshot saved: {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam stopped.")


if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)
    run_realtime_detection()
