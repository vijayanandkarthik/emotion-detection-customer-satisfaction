"""
============================================================
STEP 3: preprocess_data.py
Load, preprocess, and augment FER-2013 dataset
============================================================

Run: python step3_preprocess_data.py
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─── CONFIG ──────────────────────────────────────────────
DATA_DIR   = "data/fer2013"
IMG_SIZE   = (48, 48)
BATCH_SIZE = 32      # ↓ was 64 — smaller batches = better gradient updates

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
# FER-2013 folder names (lowercase)

# ─── DATA GENERATORS ─────────────────────────────────────
def get_data_generators():
    """
    Returns train, validation, and test data generators.
    - Train: with augmentation to improve generalization
    - Val/Test: no augmentation (only normalize)
    """

    # Training generator WITH augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,           # Normalize pixel values 0–1
        rotation_range=20,           # ↑ was 15 — more rotation variety
        width_shift_range=0.15,      # ↑ was 0.1 — more horizontal shifts
        height_shift_range=0.15,     # ↑ was 0.1 — more vertical shifts
        horizontal_flip=True,        # Mirror faces horizontally
        zoom_range=0.15,             # ↑ was 0.1 — more zoom variety
        shear_range=0.1,             # NEW — slight diagonal distortion
        brightness_range=[0.8, 1.2], # NEW — simulate different lighting
        fill_mode="nearest",         # Fill gaps after rotation/shift
        validation_split=0.2         # 20% of train → validation
    )

    # Test/Validation generator WITHOUT augmentation
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    # Load training data
    train_gen = train_datagen.flow_from_directory(
        directory=f"{DATA_DIR}/train",
        target_size=IMG_SIZE,
        color_mode="grayscale",      # FER-2013 is grayscale
        batch_size=BATCH_SIZE,
        class_mode="categorical",    # One-hot labels
        subset="training",
        shuffle=True
    )

    # Load validation data (from 20% of training set)
    val_gen = train_datagen.flow_from_directory(
        directory=f"{DATA_DIR}/train",
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )

    # Load test data
    test_gen = test_datagen.flow_from_directory(
        directory=f"{DATA_DIR}/test",
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    return train_gen, val_gen, test_gen


def visualize_samples(train_gen, n=10):
    """Show sample images from each emotion class."""
    images, labels = next(train_gen)
    class_names = list(train_gen.class_indices.keys())

    plt.figure(figsize=(15, 5))
    for i in range(n):
        plt.subplot(2, 5, i + 1)
        plt.imshow(images[i].squeeze(), cmap="gray")
        plt.title(class_names[np.argmax(labels[i])], fontsize=9)
        plt.axis("off")
    plt.suptitle("Sample Training Images (After Augmentation)", fontsize=13)
    plt.tight_layout()
    plt.savefig("outputs/sample_images.png", dpi=150)
    plt.show()
    print("Sample images saved to outputs/sample_images.png")


if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)

    print("Loading data generators...")
    train_gen, val_gen, test_gen = get_data_generators()

    print(f"\nClass mapping: {train_gen.class_indices}")
    print(f"Training samples  : {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Test samples      : {test_gen.samples}")

    print("\nVisualizing sample images...")
    visualize_samples(train_gen)
    print("\nPreprocessing complete!")
