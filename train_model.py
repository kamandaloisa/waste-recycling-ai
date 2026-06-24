import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from waste_classes import WASTE_CLASSES


BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "waste_classifier.h5"
LABELS_PATH = MODEL_DIR / "labels.json"
REPORT_PATH = MODEL_DIR / "training_report.json"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def count_images_by_class() -> dict[str, int]:
    counts = {}
    for class_name in WASTE_CLASSES:
        folder = DATASET_DIR / class_name
        counts[class_name] = sum(
            1 for path in folder.iterdir() if path.suffix.lower() in EXTENSIONS
        )
    return counts


def build_class_weights(labels: list[str], image_counts: dict[str, int]) -> dict[int, float]:
    total = sum(image_counts[label] for label in labels)
    class_count = len(labels)
    return {
        index: min(1.25, max(0.75, total / (class_count * image_counts[label])))
        for index, label in enumerate(labels)
        if image_counts[label] > 0
    }


def collect_dataset_files() -> tuple[list[str], list[int]]:
    image_paths = []
    targets = []
    for label_index, class_name in enumerate(WASTE_CLASSES):
        folder = DATASET_DIR / class_name
        paths = sorted(
            path for path in folder.iterdir() if path.suffix.lower() in EXTENSIONS
        )
        image_paths.extend(str(path) for path in paths)
        targets.extend([label_index] * len(paths))
    return image_paths, targets


def decode_image(image_path, label):
    image_bytes = tf.io.read_file(image_path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, label


def make_dataset(image_paths: list[str], targets: list[int], shuffle: bool) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, targets))
    if shuffle:
        dataset = dataset.shuffle(len(image_paths), seed=42, reshuffle_each_iteration=True)
    return dataset.map(decode_image, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE)


def build_train_val_datasets(validation_split: float) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    image_paths, targets = collect_dataset_files()
    indices = np.arange(len(image_paths))
    rng = np.random.default_rng(42)
    rng.shuffle(indices)

    validation_count = max(1, int(len(indices) * validation_split))
    validation_indices = indices[:validation_count]
    training_indices = indices[validation_count:]

    train_paths = [image_paths[index] for index in training_indices]
    train_targets = [targets[index] for index in training_indices]
    val_paths = [image_paths[index] for index in validation_indices]
    val_targets = [targets[index] for index in validation_indices]

    train_ds = make_dataset(train_paths, train_targets, shuffle=True)
    val_ds = make_dataset(val_paths, val_targets, shuffle=False)
    return train_ds, val_ds


def build_model(class_count: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomTranslation(0.08, 0.08),
            tf.keras.layers.RandomContrast(0.12),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMAGE_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih model TensorFlow/CNN klasifikasi sampah.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--validation-split", type=float, default=0.2)
    args = parser.parse_args()

    if not DATASET_DIR.exists():
        raise SystemExit("Folder dataset belum ada.")

    image_counts = count_images_by_class()
    missing_classes = [label for label, count in image_counts.items() if count == 0]
    if missing_classes:
        raise SystemExit(f"Folder kelas masih kosong: {', '.join(missing_classes)}")

    train_ds, val_ds = build_train_val_datasets(args.validation_split)
    labels = WASTE_CLASSES
    class_weights = build_class_weights(labels, image_counts)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    model, base_model = build_model(len(labels))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.4,
            patience=2,
            min_lr=0.00001,
        ),
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    base_model.trainable = True
    for layer in base_model.layers[:-45]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    fine_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.fine_tune_epochs,
        callbacks=callbacks,
        class_weight=class_weights,
    )
    loss, accuracy = model.evaluate(val_ds, verbose=0)

    MODEL_DIR.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    LABELS_PATH.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(
        json.dumps(
            {
                "model": "TensorFlow MobileNetV2 Transfer Learning",
                "image_size": IMAGE_SIZE,
                "epochs_requested": args.epochs,
                "epochs_trained": len(history.history["loss"]),
                "fine_tune_epochs_requested": args.fine_tune_epochs,
                "fine_tune_epochs_trained": len(fine_history.history["loss"]),
                "validation_loss": float(loss),
                "validation_accuracy": float(accuracy),
                "labels": labels,
                "image_counts": image_counts,
                "class_weights": {str(key): float(value) for key, value in class_weights.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Akurasi validasi TensorFlow: {accuracy * 100:.2f}%")
    print("Model TensorFlow tersimpan di:", MODEL_PATH)
    print("Label tersimpan di:", LABELS_PATH)
    print("Report tersimpan di:", REPORT_PATH)


if __name__ == "__main__":
    main()
