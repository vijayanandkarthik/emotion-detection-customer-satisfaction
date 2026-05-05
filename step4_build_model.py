"""
============================================================
STEP 4: build_model.py
Define and compile the CNN model architecture
============================================================

Run: python step4_build_model.py
"""
import graphviz
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.optimizers import Adam


def build_emotion_cnn(input_shape=(48, 48, 1), num_classes=7):
    """
    CNN Architecture for Facial Emotion Recognition.

    Architecture:
      Block 1: Conv(32) → BN → ReLU → Conv(32) → BN → ReLU → MaxPool → Dropout
      Block 2: Conv(64) → BN → ReLU → Conv(64) → BN → ReLU → MaxPool → Dropout
      Block 3: Conv(128)→ BN → ReLU → Conv(128)→ BN → ReLU → MaxPool → Dropout
      FC:      Flatten → Dense(512) → BN → ReLU → Dropout → Dense(7, Softmax)

    Why this architecture?
    - Multiple Conv layers learn increasingly complex patterns:
        Block1 → edges, textures
        Block2 → eye/mouth shapes
        Block3 → full facial expressions
    - BatchNormalization speeds up training and reduces overfitting
    - Dropout prevents the model from memorizing training data
    - L2 regularization penalizes large weights
    """

    model = models.Sequential(name="EmotionCNN")

    # ── BLOCK 1: Low-Level Feature Extraction ───────────────
    model.add(layers.Input(shape=input_shape))

    model.add(layers.Conv2D(32, (3, 3), padding="same",
                             kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))

    model.add(layers.Conv2D(32, (3, 3), padding="same",
                             kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))

    model.add(layers.MaxPooling2D(pool_size=(2, 2)))  # 48→24
    model.add(layers.Dropout(0.25))

    # ── BLOCK 2: Mid-Level Feature Extraction ───────────────
    model.add(layers.Conv2D(64, (3, 3), padding="same",
                             kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))

    model.add(layers.Conv2D(64, (3, 3), padding="same",
                             kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))

    model.add(layers.MaxPooling2D(pool_size=(2, 2)))  # 24→12
    model.add(layers.Dropout(0.25))

    # ── BLOCK 3: High-Level Feature Extraction ──────────────
    model.add(layers.Conv2D(128, (3, 3), padding="same",
                             kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))

    model.add(layers.Conv2D(128, (3, 3), padding="same",
                             kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))

    model.add(layers.MaxPooling2D(pool_size=(2, 2)))  # 12→6
    model.add(layers.Dropout(0.25))

    # ── FULLY CONNECTED LAYERS ───────────────────────────────
    model.add(layers.Flatten())          # 6×6×128 = 4608

    model.add(layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Dropout(0.5))       # Heavy dropout before output

    model.add(layers.Dense(num_classes, activation="softmax"))  # 7 emotions

    # ── COMPILE ──────────────────────────────────────────────
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = build_emotion_cnn()
    model.summary()

    # Show parameter count
    total_params = model.count_params()
    print(f"\nTotal parameters : {total_params:,}")
    print(f"Trainable params : {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")

    # Save architecture diagram (optional)
    try:
        tf.keras.utils.plot_model(
            model,
            to_file="outputs/model_architecture.png",
            show_shapes=True,
            show_layer_names=True,
            dpi=100
        )
        print("\nModel diagram saved to outputs/model_architecture.png")
    except Exception:
        print("\n(Install graphviz to generate model diagram)")
