"""
============================================================
STEP 6: evaluate_model.py
Evaluate trained model: Confusion Matrix, Precision, Recall, F1
============================================================

Run: python step6_evaluate_model.py
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score
)
from tensorflow.keras.models import load_model

from step3_preprocess_data import get_data_generators

# ─── CONFIG ──────────────────────────────────────────────
MODEL_PATH = "models/emotion_cnn_best.h5"
EMOTIONS   = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']


def evaluate_model():
    print("Loading model and test data...")
    model = load_model(MODEL_PATH)
    _, _, test_gen = get_data_generators()

    # ── Predict all test images ───────────────────────────
    print("Running predictions on test set...")
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred       = np.argmax(y_pred_probs, axis=1)    # Predicted class index
    y_true       = test_gen.classes                    # True class index

    # ── Classification Report ─────────────────────────────
    print("\n" + "=" * 55)
    print("CLASSIFICATION REPORT")
    print("=" * 55)
    print(classification_report(y_true, y_pred, target_names=EMOTIONS))

    # ── Per-class metrics ─────────────────────────────────
    precision = precision_score(y_true, y_pred, average=None)
    recall    = recall_score(y_true, y_pred, average=None)
    f1        = f1_score(y_true, y_pred, average=None)

    print(f"{'Emotion':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
    print("-" * 45)
    for i, emotion in enumerate(EMOTIONS):
        print(f"{emotion:<12} {precision[i]:>10.3f} {recall[i]:>10.3f} {f1[i]:>10.3f}")

    overall_acc = np.mean(y_pred == y_true) * 100
    print(f"\nOverall Accuracy: {overall_acc:.2f}%")

    # ── Confusion Matrix ──────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=axes[0])
    axes[0].set_title("Confusion Matrix (Raw Counts)", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("True Label")
    axes[0].set_xlabel("Predicted Label")

    # Normalized (shows per-class accuracy)
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=axes[1])
    axes[1].set_title("Confusion Matrix (Normalized)", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("True Label")
    axes[1].set_xlabel("Predicted Label")

    plt.suptitle("Emotion Detection Model — Evaluation Results", fontsize=14)
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.show()
    print("\nConfusion matrix saved to outputs/confusion_matrix.png")

    # ── Per-class Accuracy Bar Chart ──────────────────────
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
    colors = ["#FF5252" if acc < 60 else "#FFC107" if acc < 75 else "#4CAF50"
              for acc in per_class_acc]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(EMOTIONS, per_class_acc, color=colors, edgecolor="white", linewidth=1.2)
    for bar, acc in zip(bars, per_class_acc):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{acc:.1f}%", ha="center", fontsize=10, fontweight="bold")
    plt.ylim(0, 110)
    plt.title("Per-Emotion Classification Accuracy", fontsize=13, fontweight="bold")
    plt.xlabel("Emotion")
    plt.ylabel("Accuracy (%)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/per_class_accuracy.png", dpi=150)
    plt.show()
    print("Per-class accuracy chart saved to outputs/per_class_accuracy.png")


if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)
    evaluate_model()
