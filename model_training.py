"""
model_training.py
Train a lightweight CNN to classify eye state: Open (0) vs Closed (1).

Dataset expected layout:
    dataset/
        train/
            open/    *.jpg / *.png
            closed/  *.jpg / *.png
        test/
            open/
            closed/

Public datasets to use:
  - MRL Eye Dataset  : http://mrl.cs.vsb.cz/eyedataset
  - CEW Dataset      : Closed Eyes in the Wild
  - Kaggle Drowsiness: https://www.kaggle.com/datasets/prasadvpatil/mrl-dataset

Usage:
    python model_training.py
Output:
    eye_state_model.h5   (place alongside main.py)
"""

import os
import numpy as np
import matplotlib.pyplot as plt

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except ImportError:
    raise SystemExit("[ERROR] TensorFlow is required: pip install tensorflow")


# ── Config ──────────────────────────────────────────────────────────────────
IMG_SIZE     = (24, 24)
BATCH_SIZE   = 32
EPOCHS       = 30
DATASET_DIR  = "dataset"
MODEL_OUTPUT = "eye_state_model.h5"


# ── Data generators ──────────────────────────────────────────────────────────
def build_generators():
    train_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=0.15,
    )
    test_aug = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_aug.flow_from_directory(
        os.path.join(DATASET_DIR, "train"),
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training",
        shuffle=True,
    )
    val_gen = train_aug.flow_from_directory(
        os.path.join(DATASET_DIR, "train"),
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="validation",
        shuffle=False,
    )
    test_gen = test_aug.flow_from_directory(
        os.path.join(DATASET_DIR, "test"),
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False,
    )
    return train_gen, val_gen, test_gen


# ── Model architecture ────────────────────────────────────────────────────────
def build_model():
    """
    Lightweight CNN optimised for 24×24 grayscale eye patches.
    ~50 K parameters – fast enough for real-time inference.
    """
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                      input_shape=(IMG_SIZE[0], IMG_SIZE[1], 1)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.4),

        # Classifier head
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),   # 0=open, 1=closed
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    return model


# ── Training ─────────────────────────────────────────────────────────────────
def train():
    print("[INFO] Loading dataset …")
    train_gen, val_gen, test_gen = build_generators()

    print(f"[INFO] Classes: {train_gen.class_indices}")   # {'closed':0,'open':1} or vice-versa

    model = build_model()

    cb_list = [
        callbacks.EarlyStopping(patience=6, restore_best_weights=True,
                                monitor="val_accuracy"),
        callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6,
                                    monitor="val_loss", verbose=1),
        callbacks.ModelCheckpoint(MODEL_OUTPUT, save_best_only=True,
                                  monitor="val_accuracy", verbose=1),
    ]

    print("[INFO] Training …")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=cb_list,
    )

    # Evaluate on test set
    loss, acc = model.evaluate(test_gen)
    print(f"\n[RESULT] Test accuracy: {acc * 100:.2f}%  |  Loss: {loss:.4f}")
    print(f"[INFO]  Model saved → {MODEL_OUTPUT}")

    _plot_history(history)


def _plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"],     label="Train Acc")
    axes[0].plot(history.history["val_accuracy"], label="Val Acc")
    axes[0].set_title("Accuracy"); axes[0].legend()

    axes[1].plot(history.history["loss"],     label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title("Loss"); axes[1].legend()

    plt.tight_layout()
    plt.savefig("training_history.png")
    print("[INFO] Training plot saved → training_history.png")
    plt.show()


# ── Synthetic dataset helper (for demo / hackathon without real data) ─────────
def generate_synthetic_dataset(n_samples=500):
    """
    Creates a minimal synthetic dataset (random noise patches) so the
    pipeline can be tested end-to-end without a real eye dataset.
    NOT for production accuracy – only for code validation.
    """
    import cv2

    print("[INFO] Generating synthetic dataset for demo purposes …")
    for split in ("train", "test"):
        for label in ("open", "closed"):
            path = os.path.join(DATASET_DIR, split, label)
            os.makedirs(path, exist_ok=True)
            for i in range(n_samples if split == "train" else n_samples // 5):
                img = np.random.randint(0, 256, (*IMG_SIZE, 1), dtype=np.uint8)
                cv2.imwrite(os.path.join(path, f"{label}_{i:04d}.png"), img)
    print(f"[INFO] Synthetic dataset created at '{DATASET_DIR}/'")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not os.path.isdir(DATASET_DIR):
        print(f"[WARN] '{DATASET_DIR}/' not found.")
        ans = input("Generate a SYNTHETIC demo dataset? [y/N]: ").strip().lower()
        if ans == "y":
            generate_synthetic_dataset()
        else:
            print("Please place your dataset at:")
            print("  dataset/train/open/   dataset/train/closed/")
            print("  dataset/test/open/    dataset/test/closed/")
            raise SystemExit()

    train()
