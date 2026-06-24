import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from waste_ai import SKLEARN_IMAGE_SIZE, extract_sklearn_features, prepare_image
from waste_classes import WASTE_CLASSES


BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "waste_classifier.joblib"
LABELS_PATH = MODEL_DIR / "labels.json"
REPORT_PATH = MODEL_DIR / "training_report_sklearn.json"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def extract_features(image_path: Path) -> np.ndarray:
    with image_path.open("rb") as file:
        image = prepare_image(file)
    return extract_sklearn_features(image)


def load_dataset() -> tuple[np.ndarray, np.ndarray, list[str]]:
    class_dirs = [DATASET_DIR / class_name for class_name in WASTE_CLASSES]
    labels = WASTE_CLASSES
    features = []
    targets = []
    for label_index, folder in enumerate(class_dirs):
        image_paths = sorted(path for path in folder.iterdir() if path.suffix.lower() in EXTENSIONS)
        for image_path in image_paths:
            features.append(extract_features(image_path))
            targets.append(label_index)
    return np.asarray(features), np.asarray(targets), labels


def main() -> None:
    features, targets, labels = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        targets,
        test_size=0.2,
        random_state=42,
        stratify=targets,
    )
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", SVC(C=3.0, gamma="scale", probability=True)),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    report_text = classification_report(y_test, predictions, target_names=labels)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    LABELS_PATH.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(
        json.dumps(
            {
                "model": "scikit-learn SVC RBF",
                "image_size": SKLEARN_IMAGE_SIZE,
                "accuracy": float(accuracy),
                "labels": labels,
                "classification_report": report_text,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Akurasi validasi scikit-learn: {accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()
