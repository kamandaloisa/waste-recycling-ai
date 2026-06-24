import argparse
import json
import os
import random
import shutil
from pathlib import Path

from waste_classes import WASTE_CLASSES


BASE_DIR = Path(__file__).parent
YOLO_CONFIG_DIR = BASE_DIR / ".ultralytics"
YOLO_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))
DATASET_DIR = BASE_DIR / "dataset"
YOLO_DATASET_DIR = BASE_DIR / "yolo_dataset"
MODEL_DIR = BASE_DIR / "model"
YOLO_MODEL_PATH = MODEL_DIR / "yolo_waste_classifier.pt"
LABELS_PATH = MODEL_DIR / "labels.json"
REPORT_PATH = MODEL_DIR / "yolo_training_report.json"
RUNS_DIR = BASE_DIR / "runs_yolo"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def collect_images(class_name: str) -> list[Path]:
    folder = DATASET_DIR / class_name
    if not folder.exists():
        return []
    return sorted(path for path in folder.iterdir() if path.suffix.lower() in EXTENSIONS)


def rebuild_yolo_dataset(validation_split: float) -> dict[str, dict[str, int]]:
    if YOLO_DATASET_DIR.exists():
        shutil.rmtree(YOLO_DATASET_DIR)

    counts = {}
    random.seed(42)

    for class_name in WASTE_CLASSES:
        images = collect_images(class_name)
        if not images:
            raise SystemExit(f"Folder dataset/{class_name} masih kosong.")

        random.shuffle(images)
        val_count = max(1, int(len(images) * validation_split))
        val_images = images[:val_count]
        train_images = images[val_count:]

        for split_name, split_images in [("train", train_images), ("val", val_images)]:
            target_dir = YOLO_DATASET_DIR / split_name / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for index, source_path in enumerate(split_images, start=1):
                target_name = f"{class_name.lower()}_{index:04d}{source_path.suffix.lower()}"
                shutil.copy2(source_path, target_dir / target_name)

        counts[class_name] = {
            "train": len(train_images),
            "val": len(val_images),
            "total": len(images),
        }

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih YOLOv8 classification untuk klasifikasi sampah.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--base-model", default="yolov8n-cls.pt")
    parser.add_argument("--run-name", default="waste_yolo_cls")
    args = parser.parse_args()

    if not DATASET_DIR.exists():
        raise SystemExit("Folder dataset belum ada.")

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise SystemExit(
            "Library ultralytics belum terpasang. Jalankan: "
            ".venv_tf310\\Scripts\\python.exe -m pip install ultralytics"
        ) from exc

    counts = rebuild_yolo_dataset(args.validation_split)
    model = YOLO(args.base_model)
    results = model.train(
        data=str(YOLO_DATASET_DIR),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(RUNS_DIR),
        name=args.run_name,
        exist_ok=True,
    )

    best_model = Path(results.save_dir) / "weights" / "best.pt"
    if not best_model.exists():
        raise SystemExit("Model YOLO terbaik tidak ditemukan setelah training.")

    MODEL_DIR.mkdir(exist_ok=True)
    shutil.copy2(best_model, YOLO_MODEL_PATH)
    LABELS_PATH.write_text(json.dumps(WASTE_CLASSES, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(
        json.dumps(
            {
                "model": "YOLOv8 Classification",
                "base_model": args.base_model,
                "image_size": args.imgsz,
                "epochs": args.epochs,
                "batch": args.batch,
                "labels": WASTE_CLASSES,
                "image_counts": counts,
                "saved_model": str(YOLO_MODEL_PATH),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Model YOLO tersimpan di:", YOLO_MODEL_PATH)
    print("Report tersimpan di:", REPORT_PATH)


if __name__ == "__main__":
    main()
