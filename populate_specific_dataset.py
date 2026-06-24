import argparse
import json
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

from waste_classes import MIN_IMAGES_PER_CLASS, WASTE_CLASSES


BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
REALWASTE_ZIP = Path(r"C:\tmp\realwaste.zip")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

REALWASTE_MAP = {
    "Botol_Plastik": "realwaste-main/RealWaste/Plastic/",
    "Botol_Kaca": "realwaste-main/RealWaste/Glass/",
    "Kain": "realwaste-main/RealWaste/Textile Trash/",
}

COMMONS_QUERIES = {
    "Klip_Capit_Besi": [
        "paperclip",
        "paper clip",
        "binder clips",
        "binder clip",
        "bulldog clip",
    ],
    "Pulpen_Plastik": [
        "pen",
        "ballpoint",
        "ballpoint pen",
        "ballpoint pens",
        "pen stationery",
    ],
    "Spidol": [
        "marker",
        "felt tip pen",
        "marker pens",
        "marker pen",
        "whiteboard marker pen",
        "whiteboard marker",
        "permanent marker",
    ],
    "Cermin_Kaca": [
        "mirror",
        "hand mirror",
        "mirror glass",
        "glass mirror",
        "broken mirror",
    ],
    "Masker": [
        "face mask",
        "surgical mask",
        "surgical face mask",
        "medical face mask",
        "face mask disposable",
        "medical mask",
    ],
}

TITLE_FILTERS = {
    "Klip_Capit_Besi": ["clip", "paperclip", "paper clip"],
    "Pulpen_Plastik": ["pen", "ballpoint"],
    "Spidol": ["marker", "filzstift", "felt"],
    "Cermin_Kaca": ["mirror"],
    "Masker": ["mask"],
}

OPENVERSE_QUERIES = {
    "Klip_Capit_Besi": ["binder clip", "paper clip", "paperclip"],
    "Pulpen_Plastik": ["ballpoint pen", "plastic pen"],
    "Spidol": ["marker pen", "whiteboard marker"],
    "Cermin_Kaca": ["hand mirror", "mirror glass"],
    "Masker": ["surgical mask", "disposable face mask", "medical mask"],
}


def image_count(folder: Path) -> int:
    return sum(1 for path in folder.iterdir() if path.suffix.lower() in EXTENSIONS)


def normalize_image(source: Path, destination: Path) -> bool:
    try:
        with Image.open(source) as image:
            image = image.convert("RGB")
            image.thumbnail((900, 900))
            destination.parent.mkdir(parents=True, exist_ok=True)
            image.save(destination, format="JPEG", quality=88)
        return True
    except Exception:
        return False


def populate_from_realwaste(limit: int) -> None:
    if not REALWASTE_ZIP.exists():
        return

    with zipfile.ZipFile(REALWASTE_ZIP) as archive:
        for class_name, source_prefix in REALWASTE_MAP.items():
            folder = DATASET_DIR / class_name
            folder.mkdir(parents=True, exist_ok=True)
            existing = image_count(folder)
            needed = max(0, limit - existing)
            if needed == 0:
                continue

            copied = 0
            members = [
                name
                for name in archive.namelist()
                if name.startswith(source_prefix) and Path(name).suffix.lower() in EXTENSIONS
            ]
            for member in members:
                if copied >= needed:
                    break
                temp_path = BASE_DIR / "__tmp_dataset_image"
                with archive.open(member) as source, temp_path.open("wb") as target:
                    target.write(source.read())

                next_index = existing + copied + 1
                destination = folder / f"{class_name.lower()}_{next_index:03d}.jpg"
                if normalize_image(temp_path, destination):
                    copied += 1
                temp_path.unlink(missing_ok=True)
            print(f"{class_name}: tambah {copied} gambar dari RealWaste")


def commons_api(params: dict) -> dict:
    base_url = "https://commons.wikimedia.org/w/api.php"
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(
        f"{base_url}?{query}",
        headers={"User-Agent": "WasteRecyclingAIStudentProject/1.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def search_commons_images(query: str, limit: int) -> list[dict]:
    data = commons_api(
        {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {query}",
            "gsrnamespace": 6,
            "gsrlimit": min(limit, 50),
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "iiurlwidth": 640,
        }
    )
    pages = data.get("query", {}).get("pages", {})
    images = []
    for page in pages.values():
        info = page.get("imageinfo", [{}])[0]
        url = info.get("thumburl") or info.get("url", "")
        mime = info.get("mime", "")
        if url and mime.startswith("image/") and not url.lower().endswith(".svg"):
            images.append({"title": page.get("title", ""), "url": url})
    return images


def download_url(url: str, destination: Path) -> bool:
    temp_path = destination.with_suffix(".download")
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "WasteRecyclingAIStudentProject/1.0"},
        )
        with urllib.request.urlopen(request, timeout=40) as response:
            if int(response.headers.get("Content-Length", "0") or 0) > 8_000_000:
                return False
            temp_path.write_bytes(response.read())
        return normalize_image(temp_path, destination)
    except Exception:
        return False
    finally:
        temp_path.unlink(missing_ok=True)


def search_openverse_images(query: str, limit: int, page: int = 1) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "q": query,
            "page_size": min(limit, 20),
            "page": page,
            "license_type": "commercial,modification",
            "extension": "jpg,png",
        }
    )
    request = urllib.request.Request(
        f"https://api.openverse.engineering/v1/images/?{params}",
        headers={"User-Agent": "WasteRecyclingAIStudentProject/1.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.loads(response.read().decode("utf-8"))
    return [
        {"title": item.get("title", ""), "url": item.get("url", "")}
        for item in data.get("results", [])
        if item.get("url")
    ]


def populate_from_openverse(limit: int) -> None:
    for class_name, queries in OPENVERSE_QUERIES.items():
        folder = DATASET_DIR / class_name
        folder.mkdir(parents=True, exist_ok=True)
        existing = image_count(folder)
        needed = max(0, limit - existing)
        if needed == 0:
            continue

        downloaded = 0
        seen_urls = set()
        for query in queries:
            if downloaded >= needed:
                break
            for page in range(1, 8):
                if downloaded >= needed:
                    break
                try:
                    candidates = search_openverse_images(query, needed * 2, page=page)
                except Exception as exc:
                    print(f"{class_name}: gagal Openverse '{query}' halaman {page} ({exc})")
                    time.sleep(3)
                    continue

                for candidate in candidates:
                    if downloaded >= needed:
                        break
                    url = candidate["url"]
                    if url in seen_urls:
                        continue
                    seen_urls.add(url)
                    next_index = existing + downloaded + 1
                    destination = folder / f"{class_name.lower()}_{next_index:03d}.jpg"
                    if download_url(url, destination):
                        downloaded += 1
                        time.sleep(0.4)
        print(f"{class_name}: tambah {downloaded} gambar dari Openverse")


def title_matches(class_name: str, title: str) -> bool:
    keywords = TITLE_FILTERS.get(class_name)
    if not keywords:
        return True
    title_lower = title.lower()
    return any(keyword in title_lower for keyword in keywords)


def populate_from_commons(limit: int) -> None:
    for class_name, queries in COMMONS_QUERIES.items():
        folder = DATASET_DIR / class_name
        folder.mkdir(parents=True, exist_ok=True)
        existing = image_count(folder)
        needed = max(0, limit - existing)
        if needed == 0:
            continue

        downloaded = 0
        seen_urls = set()
        for query in queries:
            if downloaded >= needed:
                break
            try:
                candidates = search_commons_images(query, needed * 3)
            except Exception as exc:
                print(f"{class_name}: gagal mencari '{query}' ({exc})")
                time.sleep(3)
                continue

            for candidate in candidates:
                if downloaded >= needed:
                    break
                url = candidate["url"]
                if url in seen_urls:
                    continue
                if not title_matches(class_name, candidate.get("title", "")):
                    continue
                seen_urls.add(url)

                next_index = existing + downloaded + 1
                destination = folder / f"{class_name.lower()}_{next_index:03d}.jpg"
                if download_url(url, destination):
                    downloaded += 1
                    time.sleep(0.2)
        print(f"{class_name}: tambah {downloaded} gambar dari Wikimedia Commons")


def main() -> None:
    parser = argparse.ArgumentParser(description="Isi dataset 12 kelas dengan foto asli.")
    parser.add_argument("--limit", type=int, default=MIN_IMAGES_PER_CLASS)
    args = parser.parse_args()

    for class_name in WASTE_CLASSES:
        (DATASET_DIR / class_name).mkdir(parents=True, exist_ok=True)

    populate_from_realwaste(args.limit)
    populate_from_commons(args.limit)
    populate_from_openverse(args.limit)


if __name__ == "__main__":
    main()
