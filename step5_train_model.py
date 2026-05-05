"""
============================================================
STEP 5: train_model.py
Train the CNN model with callbacks.
After training → evaluates fully on the SEPARATE TEST SET
(data/fer2013/test/) with accuracy, loss, per-class metrics,
confusion matrix, and a Train vs Val vs Test comparison table.
============================================================

Run: python step5_train_model.py
Expected training time: ~30-60 min on CPU, ~10-15 min on GPU

Data splits used:
  TRAIN  → data/fer2013/train/  (80% of train folder, with augmentation)
  VAL    → data/fer2013/train/  (20% of train folder, no augmentation)
  TEST   → data/fer2013/test/   (completely separate folder, never seen during training)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score
)
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping,
    ReduceLROnPlateau, CSVLogger
)
from tensorflow.keras.models import load_model

from step3_preprocess_data import get_data_generators
from step4_build_model import build_emotion_cnn

# ─── CONFIG ──────────────────────────────────────────────
EPOCHS     = 120     # ↑ was 60 — graph shows model still improving at epoch 60
BATCH_SIZE = 32      # ↓ was 64 — smaller batch = more weight updates = better learning
MODEL_PATH = "models/emotion_cnn_best.h5"
EMOTIONS   = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

os.makedirs("models",  exist_ok=True)
os.makedirs("outputs", exist_ok=True)


# ─── CALLBACKS ────────────────────────────────────────────
def get_callbacks():
    """
    Callbacks control training behaviour automatically:

    1. ModelCheckpoint   → saves ONLY the best model weights (by val_accuracy)
    2. EarlyStopping     → stops training if no improvement for 10 epochs
    3. ReduceLROnPlateau → halves learning rate if stuck for 5 epochs
    4. CSVLogger         → writes every epoch's metrics to training_log.csv
    """
    return [
        ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=15,          # ↑ was 10 — give more time before stopping
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,           # ↓ was 0.5 — reduce LR more aggressively
            patience=4,           # ↓ was 5 — react faster to plateaus
            min_lr=1e-7,          # ↓ was 1e-6 — allow finer tuning
            verbose=1
        ),
        CSVLogger("outputs/training_log.csv")
    ]


# ─── PLOT 1: TRAINING CURVES ─────────────────────────────
def plot_history(history):
    """Plot Train vs Validation accuracy and loss over epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Accuracy curve ────────────────────────────────────
    axes[0].plot(history.history["accuracy"],
                 label="Train Accuracy", color="#2196F3", linewidth=2)
    axes[0].plot(history.history["val_accuracy"],
                 label="Validation Accuracy", color="#FF5722", linewidth=2, linestyle="--")
    axes[0].set_title("Accuracy over Epochs\n(Train vs Validation)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].set_ylim(0, 1)

    # ── Loss curve ────────────────────────────────────────
    axes[1].plot(history.history["loss"],
                 label="Train Loss", color="#4CAF50", linewidth=2)
    axes[1].plot(history.history["val_loss"],
                 label="Validation Loss", color="#F44336", linewidth=2, linestyle="--")
    axes[1].set_title("Loss over Epochs\n(Train vs Validation)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle("CNN Training Curves — Emotion Detection (FER-2013)", fontsize=14)
    plt.tight_layout()
    plt.savefig("outputs/training_curves.png", dpi=150)
    plt.show()
    print("Saved → outputs/training_curves.png")


# ─── PLOT 2: CONFUSION MATRIX ON TEST DATA ───────────────
def plot_confusion_matrix(y_true, y_pred):
    """Normalized confusion matrix for the TEST set."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=axes[0])
    axes[0].set_title("TEST SET — Confusion Matrix (Counts)",
                       fontsize=12, fontweight="bold")
    axes[0].set_ylabel("True Label")
    axes[0].set_xlabel("Predicted Label")

    # Normalized %
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=axes[1])
    axes[1].set_title("TEST SET — Confusion Matrix (Normalized)",
                       fontsize=12, fontweight="bold")
    axes[1].set_ylabel("True Label")
    axes[1].set_xlabel("Predicted Label")

    plt.suptitle("Test Set Evaluation — Emotion Classification", fontsize=14)
    plt.tight_layout()
    plt.savefig("outputs/test_confusion_matrix.png", dpi=150)
    plt.show()
    print("Saved → outputs/test_confusion_matrix.png")


# ─── PLOT 3: PER-CLASS TEST ACCURACY BAR CHART ───────────
def plot_per_class_accuracy(y_true, y_pred):
    """Bar chart of per-emotion accuracy on the TEST set."""
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100

    colors = [
        "#4CAF50" if acc >= 75 else
        "#FFC107" if acc >= 55 else
        "#F44336"
        for acc in per_class_acc
    ]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(EMOTIONS, per_class_acc, color=colors,
                   edgecolor="white", linewidth=1.2)
    for bar, acc in zip(bars, per_class_acc):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.8,
                 f"{acc:.1f}%", ha="center", fontsize=10, fontweight="bold")
    plt.ylim(0, 115)
    plt.title("TEST SET — Per-Emotion Classification Accuracy",
               fontsize=13, fontweight="bold")
    plt.xlabel("Emotion Class")
    plt.ylabel("Accuracy (%)")
    plt.axhline(75, color="green",  linestyle="--", alpha=0.5, label="Good (75%)")
    plt.axhline(55, color="orange", linestyle="--", alpha=0.5, label="Average (55%)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/test_per_class_accuracy.png", dpi=150)
    plt.show()
    print("Saved → outputs/test_per_class_accuracy.png")


# ─── PLOT 4: TRAIN vs VAL vs TEST COMPARISON TABLE ───────
def plot_comparison_table(train_acc, train_loss,
                           val_acc,   val_loss,
                           test_acc,  test_loss):
    """
    Summary table comparing Train / Validation / Test metrics.
    This directly answers: 'where is the test data evaluation?'
    """
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.axis("off")

    col_labels = ["Split", "Accuracy (%)", "Loss", "Data Source"]
    table_data = [
        ["TRAIN",      f"{train_acc*100:.2f}%", f"{train_loss:.4f}",
         "data/fer2013/train/ (80%, with augmentation)"],
        ["VALIDATION", f"{val_acc*100:.2f}%",   f"{val_loss:.4f}",
         "data/fer2013/train/ (20%, no augmentation)"],
        ["TEST ✓",     f"{test_acc*100:.2f}%",  f"{test_loss:.4f}",
         "data/fer2013/test/  (completely separate, never seen in training)"],
    ]

    row_colors = [
        ["#dbeafe"] * 4,   # blue  - train
        ["#fef9c3"] * 4,   # yellow - val
        ["#dcfce7"] * 4,   # green  - test
    ]

    tbl = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        cellColours=row_colors
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.2, 2.0)

    ax.set_title("Train / Validation / Test Performance Summary",
                  fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig("outputs/train_val_test_summary.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved → outputs/train_val_test_summary.png")


# ─── FULL TEST SET EVALUATION ─────────────────────────────
def evaluate_on_test_set(model, test_gen):
    """
    Run the trained model on the SEPARATE TEST SET (data/fer2013/test/).
    Prints full classification report + generates all plots.
    """
    print("\n" + "=" * 60)
    print("  EVALUATING ON TEST SET (data/fer2013/test/)")
    print("  These images were NEVER seen during training.")
    print("=" * 60)

    # Basic metrics
    test_loss, test_acc = model.evaluate(test_gen, verbose=1)
    print(f"\n  Test Accuracy : {test_acc * 100:.2f}%")
    print(f"  Test Loss     : {test_loss:.4f}")

    # Detailed predictions
    print("\nGenerating predictions on all test images...")
    test_gen.reset()
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred       = np.argmax(y_pred_probs, axis=1)
    y_true       = test_gen.classes

    # Per-class report
    print("\n" + "=" * 60)
    print("  PER-CLASS REPORT (TEST SET)")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=EMOTIONS))

    # Precision / Recall / F1 per class
    precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall    = recall_score(y_true, y_pred,    average=None, zero_division=0)
    f1        = f1_score(y_true, y_pred,         average=None, zero_division=0)

    print(f"\n  {'Emotion':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
    print("  " + "-" * 46)
    for i, emotion in enumerate(EMOTIONS):
        print(f"  {emotion:<12} {precision[i]:>10.3f} {recall[i]:>10.3f} {f1[i]:>10.3f}")

    # Plots
    plot_confusion_matrix(y_true, y_pred)
    plot_per_class_accuracy(y_true, y_pred)

    return test_loss, test_acc


# ─── MAIN ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  EMOTION DETECTION CNN — TRAINING + TEST EVALUATION")
    print("=" * 60)

    # Load all 3 splits
    print("\nLoading data generators...")
    train_gen, val_gen, test_gen = get_data_generators()

    print(f"\n  Class mapping   : {train_gen.class_indices}")
    print(f"  Train samples   : {train_gen.samples}")
    print(f"  Val samples     : {val_gen.samples}")
    print(f"  Test samples    : {test_gen.samples}  ← separate test folder")

    # Build model
    print("\nBuilding CNN model...")
    model = build_emotion_cnn(input_shape=(48, 48, 1), num_classes=7)
    model.summary()

    # ── PHASE 1: TRAIN ───────────────────────────────────
    print("\n" + "=" * 60)
    print("  PHASE 1: TRAINING  (train split + val split for monitoring)")
    print("=" * 60)

    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,        # val used ONLY for monitoring, not training
        callbacks=get_callbacks(),
        verbose=1
    )

    # Load best saved weights (from ModelCheckpoint)
    print(f"\nLoading best weights from {MODEL_PATH}...")
    model = load_model(MODEL_PATH)

    # Final train & val metrics from history
    best_epoch    = np.argmax(history.history["val_accuracy"])
    train_acc_best = history.history["accuracy"][best_epoch]
    train_loss_best= history.history["loss"][best_epoch]
    val_acc_best   = history.history["val_accuracy"][best_epoch]
    val_loss_best  = history.history["val_loss"][best_epoch]

    print(f"\n  Best epoch      : {best_epoch + 1}")
    print(f"  Train Accuracy  : {train_acc_best * 100:.2f}%")
    print(f"  Val   Accuracy  : {val_acc_best   * 100:.2f}%")

    # Plot training curves
    plot_history(history)

    # ── PHASE 2: TEST SET EVALUATION ─────────────────────
    print("\n" + "=" * 60)
    print("  PHASE 2: TEST SET EVALUATION")
    print("  Using → data/fer2013/test/ (completely unseen data)")
    print("=" * 60)

    test_loss, test_acc = evaluate_on_test_set(model, test_gen)

    # ── PHASE 3: SUMMARY TABLE ───────────────────────────
    print("\n" + "=" * 60)
    print("  PHASE 3: TRAIN vs VAL vs TEST COMPARISON")
    print("=" * 60)

    plot_comparison_table(
        train_acc_best, train_loss_best,
        val_acc_best,   val_loss_best,
        test_acc,       test_loss
    )

    print("\n" + "=" * 60)
    print("  ALL DONE!")
    print(f"  Best model      : {MODEL_PATH}")
    print(f"  Test Accuracy   : {test_acc * 100:.2f}%")
    print(f"  Outputs saved to: outputs/")
    print("=" * 60)
