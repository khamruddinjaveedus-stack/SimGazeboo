"""Train the Sim Golazo gesture CNN.

Loads images from dataset/gesture_dataset/<class>/*.jpg and fine-tunes
MobileNetV2 to classify the 5 gestures. Saves the trained model to
models/gesture_cnn.h5 and the class index map to models/gesture_cnn.classes.json.

Usage:
    python train_gesture_model.py
    python train_gesture_model.py --epochs 12 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Suppress TF info-level chatter
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("train")


def build_model(num_classes: int) -> tf.keras.Model:
    """Fine-tuned MobileNetV2: pretrained backbone + small classifier head."""
    base = MobileNetV2(input_shape=(224, 224, 3),
                       include_top=False, weights="imagenet")
    # Freeze the first ~100 layers, fine-tune the rest
    for layer in base.layers[:100]:
        layer.trainable = False
    for layer in base.layers[100:]:
        layer.trainable = True

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = preprocess_input(inputs)
    x = base(x, training=True)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def make_datasets(data_dir: str, batch_size: int):
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(224, 224),
        batch_size=batch_size,
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(224, 224),
        batch_size=batch_size,
    )
    class_names = train_ds.class_names
    log.info("Found %d classes: %s", len(class_names), class_names)

    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
        layers.RandomBrightness(0.15),
        layers.RandomContrast(0.10),
    ])
    train_ds = train_ds.map(lambda x, y: (augment(x, training=True), y))

    autotune = tf.data.AUTOTUNE
    return (train_ds.cache().prefetch(autotune),
            val_ds.cache().prefetch(autotune),
            class_names)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset/gesture_dataset")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", default="models/gesture_cnn.h5")
    args = parser.parse_args()

    if not Path(args.data).is_dir():
        log.error("Dataset directory not found: %s", args.data)
        log.error("Run capture_dataset.py first to collect images.")
        return 1
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Sim Golazo gesture CNN training")
    print("=" * 60)
    print(f"Data:      {Path(args.data).resolve()}")
    print(f"Epochs:    {args.epochs}")
    print(f"Batch:     {args.batch_size}")
    print(f"Output:    {Path(args.output).resolve()}")
    print("=" * 60)

    train_ds, val_ds, class_names = make_datasets(args.data, args.batch_size)
    model = build_model(len(class_names))

    print("\nModel summary:")
    model.summary(print_fn=print)
    print()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4,
            restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            args.output, monitor="val_accuracy",
            save_best_only=True, verbose=1,
        ),
    ]

    history = model.fit(
        train_ds, validation_data=val_ds,
        epochs=args.epochs, callbacks=callbacks,
    )

    # Save class map
    map_path = Path(args.output).with_suffix(".classes.json")
    with map_path.open("w") as f:
        json.dump({i: n for i, n in enumerate(class_names)}, f, indent=2)
    log.info("Saved class map to %s", map_path)

    # Final evaluation
    final_acc = max(history.history.get("val_accuracy", [0]))
    print()
    print("=" * 60)
    print(f"Training complete. Best val_accuracy: {final_acc:.3f}")
    print(f"Model saved to: {Path(args.output).resolve()}")
    print(f"Class map:      {map_path.resolve()}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
