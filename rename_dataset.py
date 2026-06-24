from pathlib import Path


BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
CLASSES = {
    "Plastik": "plastik",
    "Kertas": "kertas",
    "Kardus": "kardus",
    "Kaleng_Logam": "kaleng_logam",
    "Kaca": "kaca",
    "Organik": "organik",
}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    for class_name, prefix in CLASSES.items():
        folder = DATASET_DIR / class_name
        folder.mkdir(parents=True, exist_ok=True)
        files = sorted(path for path in folder.iterdir() if path.suffix.lower() in EXTENSIONS)

        for index, path in enumerate(files, start=1):
            temporary = folder / f"__tmp_{index:03d}{path.suffix.lower()}"
            path.rename(temporary)

        temporary_files = sorted(folder.glob("__tmp_*"))
        for index, path in enumerate(temporary_files, start=1):
            final = folder / f"{prefix}_{index:03d}{path.suffix.lower()}"
            path.rename(final)

        print(f"{class_name}: {len(temporary_files)} file dirapikan")


if __name__ == "__main__":
    main()
