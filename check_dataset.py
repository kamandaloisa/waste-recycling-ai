from pathlib import Path

from waste_classes import MIN_IMAGES_PER_CLASS, WASTE_CLASSES


BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    total = 0
    print("Jumlah gambar dataset:\n")
    for class_name in WASTE_CLASSES:
        folder = DATASET_DIR / class_name
        folder.mkdir(parents=True, exist_ok=True)
        count = sum(1 for path in folder.iterdir() if path.suffix.lower() in EXTENSIONS)
        total += count
        status = "OK" if count >= MIN_IMAGES_PER_CLASS else "KURANG"
        print(f"{class_name:18} {count:3d} gambar  {status}")
    print(f"\nTotal: {total} gambar")


if __name__ == "__main__":
    main()
