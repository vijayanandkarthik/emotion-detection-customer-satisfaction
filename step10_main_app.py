"""
============================================================
STEP 10: main_app.py
FULL INTEGRATED SYSTEM
Webcam + Voice + Fusion + Real-Time Dashboard
============================================================

Run: python step10_main_app.py
Controls:
  q → quit
  s → screenshot
  r → start/stop voice recording
  d → show session dashboard
"""

import cv2
import numpy as np
import threading
import time
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import deque, Counter
from tensorflow.keras.models import load_model

from step9_emotion_fusion import fuse_emotions, SatisfactionTracker, EMOTION_SATISFACTION

# ─── CONFIG ──────────────────────────────────────────────
FACE_MODEL_PATH  = "models/emotion_cnn_best.h5"
HAAR_CASCADE     = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

EMOTIONS  = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

EMOTION_COLORS = {
    'Happy'   : (0, 220, 0),     'Surprise': (0, 200, 180),
    'Neutral' : (180, 180, 180), 'Sad'     : (180, 80, 0),
    'Fear'    : (160, 0, 160),   'Angry'   : (0, 0, 240),
    'Disgust' : (0, 80, 180),
}

SAT_COLORS = {
    'SATISFIED'   : (0, 200, 0),
    'AVERAGE'     : (0, 140, 255),
    'DISSATISFIED': (0, 0, 230),
}


class EmotionApp:
    def __init__(self):
        print("Loading face model...")
        self.face_model    = load_model(FACE_MODEL_PATH)
        self.face_cascade  = cv2.CascadeClassifier(HAAR_CASCADE)

        self.tracker       = SatisfactionTracker()
        self.emotion_history = deque(maxlen=10)   # smoothing buffer

        self.voice_emotion  = "Neutral"
        self.voice_conf     = 50.0
        self.voice_active   = False

        self.screenshot_n   = 0
        os.makedirs("outputs", exist_ok=True)

    def preprocess_face(self, roi):
        face = cv2.resize(roi, (48, 48))
        face = face.astype("float32") / 255.0
        return np.expand_dims(np.expand_dims(face, -1), 0)

    def record_voice_async(self):
        """Record voice in background thread."""
        try:
            from step8_voice_emotion import predict_voice_emotion
            self.voice_active = True
            emotion, conf, _ = predict_voice_emotion()
            self.voice_emotion = emotion
            self.voice_conf    = conf
            self.voice_active  = False
            print(f"[Voice] → {emotion} ({conf:.0f}%)")
        except Exception as e:
            print(f"[Voice] Error: {e}")
            self.voice_active = False

    def save_dashboard(self):
        """Generate and save a satisfaction dashboard PNG."""
        records = self.tracker.records
        if not records:
            print("No data to plot.")
            return

        emotions = [r["emotion"] for r in records]
        scores   = [r["score"]   for r in records]
        ec       = Counter(emotions)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.patch.set_facecolor("#1a1a2e")

        # ── Score over time ───────────────────────────────
        ax = axes[0]
        ax.set_facecolor("#16213e")
        ax.plot(scores, color="#00b4d8", linewidth=2)
        ax.fill_between(range(len(scores)), scores, alpha=0.3, color="#00b4d8")
        ax.axhline(70, color="#4ade80", linestyle="--", alpha=0.5, label="Satisfied (70)")
        ax.axhline(40, color="#fb923c", linestyle="--", alpha=0.5, label="Average (40)")
        ax.set_title("Satisfaction Score Over Time", color="white", fontweight="bold")
        ax.set_xlabel("Reading #", color="gray")
        ax.set_ylabel("Score", color="gray")
        ax.tick_params(colors="gray")
        ax.legend(fontsize=8)
        ax.spines["bottom"].set_color("#333")
        ax.spines["left"].set_color("#333")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # ── Emotion distribution bar ──────────────────────
        ax = axes[1]
        ax.set_facecolor("#16213e")
        em_names = list(ec.keys())
        em_vals  = list(ec.values())
        bar_colors = [EMOTION_COLORS.get(e, (150, 150, 150)) for e in em_names]
        bar_colors_norm = [(r/255, g/255, b/255) for b, g, r in bar_colors]
        bars = ax.bar(em_names, em_vals, color=bar_colors_norm, edgecolor="#333")
        for bar, val in zip(bars, em_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(val), ha="center", color="white", fontsize=9)
        ax.set_title("Emotion Distribution", color="white", fontweight="bold")
        ax.tick_params(colors="gray", axis="both")
        ax.spines["bottom"].set_color("#333")
        ax.spines["left"].set_color("#333")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # ── Satisfaction pie ──────────────────────────────
        ax = axes[2]
        ax.set_facecolor("#16213e")
        sat_counts = Counter()
        for e in emotions:
            label, _ = EMOTION_SATISFACTION.get(e, ("AVERAGE", 50))
            sat_counts[label] += 1
        pie_labels = list(sat_counts.keys())
        pie_vals   = list(sat_counts.values())
        pie_colors = [
            ("#4ade80" if l == "SATISFIED" else "#fb923c" if l == "AVERAGE" else "#f87171")
            for l in pie_labels
        ]
        ax.pie(pie_vals, labels=pie_labels, colors=pie_colors,
               autopct="%1.0f%%", textprops={"color": "white"},
               wedgeprops={"edgecolor": "#1a1a2e"})
        ax.set_title("Satisfaction Breakdown", color="white", fontweight="bold")

        summary = self.tracker.get_summary()
        fig.suptitle(
            f"Customer Satisfaction Dashboard  |  Overall: {summary.get('overall_satisfaction','N/A')}  |"
            f"  Avg Score: {summary.get('avg_score', 0)}/100",
            color="white", fontsize=13, fontweight="bold"
        )
        plt.tight_layout()
        fname = f"outputs/dashboard_{int(time.time())}.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f"Dashboard saved: {fname}")
        return fname

    def run(self):
        # Windows fix — use DirectShow instead of MSMF
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Camera index 0 failed, trying index 1...")
            cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("ERROR: Cannot open webcam!")
            print("Check: Is camera connected? Is another app using it?")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n" + "=" * 50)
        print("  Emotion Detection — Customer Satisfaction")
        print("  q=Quit  s=Screenshot  r=Record Voice  d=Dashboard")
        print("=" * 50)

        fps_start = time.time()
        frame_n   = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_n += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(48, 48))

            for (x, y, w, h) in faces:
                roi = gray[y:y+h, x:x+w]
                inp = self.preprocess_face(roi)
                preds = self.face_model.predict(inp, verbose=0)[0]
                self.emotion_history.append(preds)
                avg_preds  = np.mean(self.emotion_history, axis=0)
                face_emo   = EMOTIONS[np.argmax(avg_preds)]
                face_conf  = avg_preds[np.argmax(avg_preds)] * 100

                # Fusion
                result = fuse_emotions(face_emo, face_conf, self.voice_emotion, self.voice_conf)
                final_emo   = result["final_emotion"]
                satisfaction = result["satisfaction"]
                sat_score   = result["satisfaction_score"]

                # Log to tracker every 10 frames
                if frame_n % 10 == 0:
                    self.tracker.log(final_emo, sat_score)

                # Draw bounding box
                bc = EMOTION_COLORS.get(face_emo, (200, 200, 200))
                cv2.rectangle(frame, (x, y), (x+w, y+h), bc, 2)

                # Emotion label
                lbl = f"{face_emo} {face_conf:.0f}%"
                cv2.rectangle(frame, (x, y-30), (x+len(lbl)*11+4, y), bc, -1)
                cv2.putText(frame, lbl, (x+4, y-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 2)

                # Satisfaction label
                sc = SAT_COLORS.get(satisfaction, (180,180,180))
                cv2.rectangle(frame, (x, y+h), (x+w, y+h+28), sc, -1)
                cv2.putText(frame, f"{satisfaction} ({sat_score})",
                            (x+4, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)

            # ── HUD ──────────────────────────────────────
            fps = frame_n / max(time.time() - fps_start, 0.001)
            cv2.rectangle(frame, (0, 0), (330, 90), (15, 15, 15), -1)
            cv2.putText(frame, "Emotion Detection System", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1)
            cv2.putText(frame, f"FPS: {fps:.1f}  Faces: {len(faces)}", (8, 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200,200,200), 1)
            voice_status = "RECORDING..." if self.voice_active else f"Voice: {self.voice_emotion}"
            cv2.putText(frame, voice_status, (8, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255,200,0), 1)
            cv2.putText(frame, f"Readings: {len(self.tracker.records)}", (8, 84),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,150), 1)

            cv2.imshow("Emotion Detection — Customer Satisfaction", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.screenshot_n += 1
                fname = f"outputs/screenshot_{self.screenshot_n:03d}.png"
                cv2.imwrite(fname, frame)
                print(f"Screenshot: {fname}")
            elif key == ord('r') and not self.voice_active:
                t = threading.Thread(target=self.record_voice_async, daemon=True)
                t.start()
            elif key == ord('d'):
                self.save_dashboard()
                self.tracker.print_summary()

        cap.release()
        cv2.destroyAllWindows()

        # Final session report
        print("\nSession ended.")
        self.tracker.print_summary()
        self.save_dashboard()


if __name__ == "__main__":
    app = EmotionApp()
    app.run()
