import json
import os
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

try:
    import cv2
except Exception:
    cv2 = None


BASE_DIR = Path(__file__).parent
YOLO_CONFIG_DIR = BASE_DIR / ".ultralytics"
YOLO_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))
MODEL_DIR = BASE_DIR / "model"
SKLEARN_MODEL_PATH = MODEL_DIR / "waste_classifier.joblib"
TENSORFLOW_MODEL_PATH = MODEL_DIR / "waste_classifier.h5"
YOLO_MODEL_PATH = MODEL_DIR / "yolo_waste_classifier.pt"
LABELS_PATH = MODEL_DIR / "labels.json"
SKLEARN_IMAGE_SIZE = (64, 64)
TENSORFLOW_IMAGE_SIZE = (224, 224)

LABEL_ALIASES = {
    "Botol_Plastik": "Botol Plastik",
    "Botol_Kaca": "Botol Kaca",
    "Kaleng_Logam": "Kaleng/Logam",
    "Klip_Capit_Besi": "Klip/Capit Besi",
    "Pulpen_Plastik": "Pulpen Plastik",
    "Cermin_Kaca": "Cermin/Kaca",
    "Plastik": "Botol Plastik",
    "Kaca": "Botol Kaca",
}

PLASTIC_GLASS_MARGIN = 0.18
LOW_CONFIDENCE_THRESHOLD = 0.65
SMALL_OBJECT_LABELS = {"Spidol", "Pulpen Plastik", "Klip/Capit Besi"}
PAPER_CARDBOARD_OVERRIDE_LABELS = {"Spidol", "Pulpen Plastik", "Klip/Capit Besi", "Masker"}


@dataclass
class WasteInfo:
    label: str
    price_per_kg: int
    recyclable_potential: str
    recommendation: str


WASTE_DATABASE = {
    "Botol Plastik": WasteInfo(
        label="Botol Plastik",
        price_per_kg=2500,
        recyclable_potential="Tinggi",
        recommendation="Dijual ke bank sampah atau didaur ulang menjadi bijih/plastik baru.",
    ),
    "Botol Kaca": WasteInfo(
        label="Botol Kaca",
        price_per_kg=1000,
        recyclable_potential="Sedang",
        recommendation="Dikumpulkan terpisah, dijual, atau digunakan kembali jika masih layak.",
    ),
    "Kertas": WasteInfo(
        label="Kertas",
        price_per_kg=1500,
        recyclable_potential="Sedang",
        recommendation="Dijual ke pengepul atau didaur ulang menjadi kertas daur ulang.",
    ),
    "Kardus": WasteInfo(
        label="Kardus",
        price_per_kg=1800,
        recyclable_potential="Tinggi",
        recommendation="Dijual ke bank sampah atau industri daur ulang kardus.",
    ),
    "Kaleng/Logam": WasteInfo(
        label="Kaleng/Logam",
        price_per_kg=5000,
        recyclable_potential="Tinggi",
        recommendation="Dijual karena memiliki nilai ekonomi tinggi untuk industri logam.",
    ),
    "Klip/Capit Besi": WasteInfo(
        label="Klip/Capit Besi",
        price_per_kg=4000,
        recyclable_potential="Tinggi",
        recommendation="Dikumpulkan bersama logam kecil lalu dijual ke pengepul logam.",
    ),
    "Pulpen Plastik": WasteInfo(
        label="Pulpen Plastik",
        price_per_kg=500,
        recyclable_potential="Rendah",
        recommendation="Dipilah sebagai plastik campuran; isi tinta dipisahkan jika memungkinkan.",
    ),
    "Spidol": WasteInfo(
        label="Spidol",
        price_per_kg=500,
        recyclable_potential="Rendah",
        recommendation="Dipilah sebagai plastik campuran; bagian tinta/residu dipisahkan jika memungkinkan.",
    ),
    "Kain": WasteInfo(
        label="Kain",
        price_per_kg=1000,
        recyclable_potential="Sedang",
        recommendation="Dijual/donasikan jika layak, atau diolah menjadi lap dan produk tekstil daur ulang.",
    ),
    "Cermin/Kaca": WasteInfo(
        label="Cermin/Kaca",
        price_per_kg=500,
        recyclable_potential="Sedang",
        recommendation="Dikumpulkan terpisah dan diberi pelindung agar tidak membahayakan petugas.",
    ),
    "Masker": WasteInfo(
        label="Masker",
        price_per_kg=0,
        recyclable_potential="Rendah",
        recommendation="Dipisahkan sebagai sampah residu/medis ringan dan tidak dijual ke bank sampah.",
    ),
    "Organik": WasteInfo(
        label="Organik",
        price_per_kg=500,
        recyclable_potential="Rendah",
        recommendation="Diolah menjadi kompos atau bahan biogas.",
    ),
}

CONDITION_MULTIPLIER = {
    "Baik/Bersih": 1.0,
    "Sedang": 0.7,
    "Rusak/Kotor": 0.4,
}


def format_rupiah(value: float) -> str:
    return f"Rp{value:,.0f}".replace(",", ".")


def prepare_image(image_file) -> Image.Image:
    return Image.open(image_file).convert("RGB")


def preprocess_with_opencv(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    array = np.asarray(image.convert("RGB"))
    if cv2 is None:
        resized = Image.fromarray(array).resize(size)
        return np.asarray(resized, dtype=np.float32) / 255.0

    bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    denoised = cv2.GaussianBlur(bgr, (3, 3), 0)
    resized = cv2.resize(denoised, size, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 255.0
    return normalized


def center_crop(image: Image.Image, crop_ratio: float) -> Image.Image:
    width, height = image.size
    crop_width = int(width * crop_ratio)
    crop_height = int(height * crop_ratio)
    left = max(0, (width - crop_width) // 2)
    top = max(0, (height - crop_height) // 2)
    right = min(width, left + crop_width)
    bottom = min(height, top + crop_height)
    return image.crop((left, top, right, bottom))


def prediction_views(image: Image.Image) -> list[Image.Image]:
    return [
        image,
        center_crop(image, 0.90),
        center_crop(image, 0.75),
        center_crop(image, 0.60),
    ]


def extract_sklearn_features(image: Image.Image) -> np.ndarray:
    array = preprocess_with_opencv(image, SKLEARN_IMAGE_SIZE)
    color_mean = array.mean(axis=(0, 1))
    color_std = array.std(axis=(0, 1))
    pixels = array.reshape(-1)
    return np.concatenate([pixels, color_mean, color_std])


def looks_like_clear_plastic_packaging(image: Image.Image) -> bool:
    array = np.asarray(image.convert("RGB").resize((160, 160)), dtype=np.float32) / 255.0
    max_channel = array.max(axis=2)
    min_channel = array.min(axis=2)
    saturation = max_channel - min_channel
    brightness = array.mean(axis=2)

    clear_or_reflective_ratio = float(((brightness > 0.58) & (saturation < 0.18)).mean())
    colored_label_ratio = float((saturation > 0.30).mean())
    very_dark_ratio = float((brightness < 0.18).mean())

    return (
        clear_or_reflective_ratio > 0.18
        and colored_label_ratio > 0.015
        and very_dark_ratio < 0.45
    )


def paper_cardboard_material_score(image: Image.Image) -> dict[str, float]:
    array = np.asarray(center_crop(image, 0.82).convert("RGB").resize((180, 180)), dtype=np.float32) / 255.0
    red = array[:, :, 0]
    green = array[:, :, 1]
    blue = array[:, :, 2]
    max_channel = array.max(axis=2)
    min_channel = array.min(axis=2)
    saturation = max_channel - min_channel
    brightness = array.mean(axis=2)

    light_paper = (brightness > 0.58) & (saturation < 0.20)
    cardboard_brown = (
        (red > 0.34)
        & (green > 0.24)
        & (blue < 0.34)
        & (red >= green * 0.92)
        & (green >= blue * 1.10)
        & (saturation > 0.08)
    )
    strong_color = (saturation > 0.34) & (brightness > 0.22)
    very_dark = brightness < 0.16

    return {
        "paper_ratio": float(light_paper.mean()),
        "cardboard_ratio": float(cardboard_brown.mean()),
        "paper_cardboard_ratio": float((light_paper | cardboard_brown).mean()),
        "strong_color_ratio": float(strong_color.mean()),
        "very_dark_ratio": float(very_dark.mean()),
    }


def paper_cardboard_override_label(
    current_label: str,
    current_confidence: float,
    image: Image.Image,
) -> str | None:
    material = paper_cardboard_material_score(image)
    likely_paper = (
        material["paper_ratio"] > 0.42
        and material["paper_cardboard_ratio"] > 0.45
        and material["cardboard_ratio"] < 0.18
        and material["strong_color_ratio"] < 0.18
        and material["very_dark_ratio"] < 0.42
    )
    likely_cardboard = (
        material["cardboard_ratio"] > 0.10
        and material["paper_cardboard_ratio"] > 0.45
        and material["strong_color_ratio"] < 0.25
        and material["very_dark_ratio"] < 0.42
    )

    if not (likely_paper or likely_cardboard):
        return None

    if current_label in PAPER_CARDBOARD_OVERRIDE_LABELS or current_confidence < 0.78:
        return "Kardus" if likely_cardboard else "Kertas"

    return None


def load_classifier():
    if YOLO_MODEL_PATH.exists():
        try:
            from ultralytics import YOLO
        except Exception:
            pass
        else:
            yolo_model = YOLO(str(YOLO_MODEL_PATH))
            names = yolo_model.names
            yolo_labels = [names[index] for index in sorted(names)]
            return {"type": "yolo", "model": yolo_model}, yolo_labels

    if not LABELS_PATH.exists():
        return None, []

    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    if TENSORFLOW_MODEL_PATH.exists():
        try:
            import tensorflow as tf
        except Exception:
            pass
        else:
            return {"type": "tensorflow", "model": tf.keras.models.load_model(TENSORFLOW_MODEL_PATH)}, labels

    if SKLEARN_MODEL_PATH.exists():
        return {"type": "sklearn", "model": joblib.load(SKLEARN_MODEL_PATH)}, labels

    return None, labels


def label_name(label: str) -> str:
    return LABEL_ALIASES.get(label, label)


def tensorflow_predictions(model, image: Image.Image) -> np.ndarray:
    arrays = [
        preprocess_with_opencv(view, TENSORFLOW_IMAGE_SIZE) * 255.0
        for view in prediction_views(image)
    ]
    batch = np.asarray(arrays, dtype=np.float32)
    predictions = model["model"].predict(batch, verbose=0)
    return predictions.mean(axis=0)


def yolo_predictions(model, image: Image.Image) -> tuple[list[str], np.ndarray]:
    array = np.asarray(image.convert("RGB"))
    result = model["model"].predict(source=array, verbose=False)[0]
    probabilities = result.probs.data.cpu().numpy().astype(np.float32)
    names = result.names
    labels = [names[index] for index in range(len(probabilities))]
    return labels, probabilities


def apply_prediction_rules(
    predictions: np.ndarray,
    labels: list[str],
    image: Image.Image,
) -> tuple[int, float]:
    index = int(np.argmax(predictions))
    confidence = float(predictions[index])

    label_names = [label_name(label) for label in labels]
    if "Botol Kaca" in label_names and "Botol Plastik" in label_names:
        glass_index = label_names.index("Botol Kaca")
        plastic_index = label_names.index("Botol Plastik")
        glass_score = float(predictions[glass_index])
        plastic_score = float(predictions[plastic_index])

        if (
            label_names[index] == "Botol Kaca"
            and (
                plastic_score >= glass_score - PLASTIC_GLASS_MARGIN
                or looks_like_clear_plastic_packaging(image)
            )
        ):
            index = plastic_index
            confidence = max(plastic_score, 0.75)

    current_label = label_names[index]
    override_label = paper_cardboard_override_label(current_label, confidence, image)
    if override_label in label_names:
        paper_cardboard_labels = ["Kertas", "Kardus"]
        paper_cardboard_indices = [
            label_names.index(label)
            for label in paper_cardboard_labels
            if label in label_names
        ]
        if paper_cardboard_indices:
            index = max(paper_cardboard_indices, key=lambda item: float(predictions[item]))
        else:
            index = label_names.index(override_label)
        confidence = max(float(predictions[index]), 0.80)

    current_label = label_names[index]
    if current_label in SMALL_OBJECT_LABELS and confidence < 0.82:
        broad_labels = ["Kertas", "Kardus", "Botol Plastik", "Botol Kaca", "Kaleng/Logam", "Organik"]
        broad_indices = [label_names.index(label) for label in broad_labels if label in label_names]
        if broad_indices:
            broad_index = max(broad_indices, key=lambda item: float(predictions[item]))
            broad_score = float(predictions[broad_index])
            if broad_score >= confidence * 0.65:
                index = broad_index
                confidence = max(broad_score, 0.66)

    return index, confidence


def classify_image_with_scores(
    model,
    labels: list[str],
    image: Image.Image,
) -> tuple[str, float, list[tuple[str, float]]]:
    if model["type"] == "yolo":
        yolo_labels, predictions = yolo_predictions(model, image)
        index, confidence = apply_prediction_rules(predictions, yolo_labels, image)
        top_indices = np.argsort(predictions)[::-1][:3]
        top_predictions = [
            (label_name(yolo_labels[top_index]), float(predictions[top_index]))
            for top_index in top_indices
        ]
        return label_name(yolo_labels[index]), confidence, top_predictions

    if model["type"] == "sklearn":
        features = extract_sklearn_features(image).reshape(1, -1)
        index = int(model["model"].predict(features)[0])
        if hasattr(model["model"], "predict_proba"):
            probabilities = model["model"].predict_proba(features)[0]
            confidence = float(np.max(probabilities))
        else:
            confidence = 1.0
        top_predictions = [(label_name(labels[index]), confidence)]
    else:
        predictions = tensorflow_predictions(model, image)
        index, confidence = apply_prediction_rules(predictions, labels, image)
        top_indices = np.argsort(predictions)[::-1][:3]
        top_predictions = [
            (label_name(labels[top_index]), float(predictions[top_index]))
            for top_index in top_indices
        ]

    return label_name(labels[index]), confidence, top_predictions


def classify_image(model, labels: list[str], image: Image.Image) -> tuple[str, float]:
    label, confidence, _ = classify_image_with_scores(model, labels, image)
    return label, confidence


def recommendation_for(label: str, condition: str, weight: float) -> dict:
    if label not in WASTE_DATABASE:
        raise ValueError(f"Label {label} belum ada di database rekomendasi.")
    if condition not in CONDITION_MULTIPLIER:
        raise ValueError(f"Kondisi {condition} tidak valid.")

    waste = WASTE_DATABASE[label]
    multiplier = CONDITION_MULTIPLIER[condition]
    economic_value = waste.price_per_kg * weight * multiplier

    if condition == "Rusak/Kotor" and label in {"Kertas", "Kardus", "Kain"}:
        processing = "Diproses menjadi energi atau kompos campuran jika sudah tidak layak jual."
    else:
        processing = waste.recommendation

    return {
        "jenis_sampah": label,
        "kondisi": condition,
        "berat_kg": weight,
        "potensi_daur_ulang": waste.recyclable_potential,
        "harga_dasar_per_kg": waste.price_per_kg,
        "nilai_ekonomi": economic_value,
        "nilai_ekonomi_rupiah": format_rupiah(economic_value),
        "rekomendasi_pengolahan": processing,
    }
