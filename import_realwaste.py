import json
import shutil
import zipfile
from pathlib import Path


BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
ZIP_PATH = Path(r"C:\tmp\realwaste.zip")
TARGET_PER_CLASS = 300

CLASS_MAP = {
    "Plastik": ["Plastic"],
    "Kertas": ["Paper"],
    "Kardus": ["Cardboard"],
    "Kaleng_Logam": ["Metal"],
    "Kaca": ["Glass"],
    "Organik": ["Food Organics", "Vegetation"],
}

PREFIXES = {
    "Plastik": "plastik",
    "Kertas": "kertas",
    "Kardus": "kardus",
    "Kaleng_Logam": "kaleng_logam",
    "Kaca": "kaca",
    "Organik": "organik",
}

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def source_class(path: str) -> str | None:
    parts = Path(path).parts
    if len(parts) >= 4 and parts[0] == "realwaste-main" and parts[1] == "RealWaste":
        return parts[2]
    return None


def clear_target(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            path.unlink()


def main() -> None:
    if not ZIP_PATH.exists():
        raise SystemExit(f"Zip tidak ditemukan: {ZIP_PATH}")

    imported = {}
    with zipfile.ZipFile(ZIP_PATH) as archive:
        names = [
            name
            for name in archive.namelist()
            if Path(name).suffix.lower() in EXTENSIONS and source_class(name)
        ]

        for target_class, source_classes in CLASS_MAP.items():
            target_folder = DATASET_DIR / target_class
            clear_target(target_folder)
            candidates = [
                name
                for name in names
                if source_class(name) in source_classes
            ]
            candidates = sorted(candidates)[:TARGET_PER_CLASS]

            for index, member in enumerate(candidates, start=1):
                suffix = Path(member).suffix.lower()
                target = target_folder / f"{PREFIXES[target_class]}_{index:03d}{suffix}"
                with archive.open(member) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)

            imported[target_class] = {
                "count": len(candidates),
                "source_classes": source_classes,
            }
            print(f"{target_class}: {len(candidates)} gambar")

    report_path = DATASET_DIR / "realwaste_import_report.json"
    report_path.write_text(json.dumps(imported, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
