import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import unquote

import requests
from PIL import Image


BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
REPORT_PATH = DATASET_DIR / "download_report.json"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"

CLASSES = {
    "Plastik": [
        "plastic bottle waste",
        "plastic bag waste",
        "plastic cup trash",
        "plastic packaging waste",
        "discarded plastic bottle",
    ],
    "Kertas": [
        "waste paper",
        "old newspaper",
        "paper recycling",
        "discarded paper",
        "paper trash",
    ],
    "Kardus": [
        "cardboard waste",
        "cardboard box recycling",
        "discarded cardboard",
        "corrugated cardboard waste",
        "cardboard trash",
    ],
    "Kaleng_Logam": [
        "aluminium can waste",
        "tin can waste",
        "metal cans recycling",
        "discarded cans",
        "scrap metal waste",
    ],
    "Kaca": [
        "glass bottle waste",
        "glass recycling",
        "discarded glass bottle",
        "broken glass waste",
        "glass jar waste",
    ],
    "Organik": [
        "food waste",
        "fruit peel waste",
        "vegetable waste",
        "organic waste",
        "compost food scraps",
    ],
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
BAD_WORDS = {
    "diagram",
    "icon",
    "logo",
    "map",
    "chart",
    "svg",
    "symbol",
}


def safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:80] or "image"


def commons_search(query: str, limit: int = 50) -> list[dict]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|mime|size",
        "iiurlwidth": 900,
        "origin": "*",
    }
    response = requests.get(COMMONS_API, params=params, timeout=30)
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})
    return list(pages.values())


def is_usable(page: dict) -> bool:
    title = unquote(page.get("title", "")).lower()
    if any(word in title for word in BAD_WORDS):
        return False
    info = (page.get("imageinfo") or [{}])[0]
    mime = info.get("mime", "")
    width = int(info.get("width", 0) or 0)
    height = int(info.get("height", 0) or 0)
    return mime.startswith("image/") and width >= 250 and height >= 250


def download_image(page: dict, output_dir: Path, prefix: str, index: int) -> Path | None:
    info = page["imageinfo"][0]
    url = info.get("thumburl") or info.get("url")
    title = page.get("title", "image")
    suffix = Path(title).suffix.lower()
    if suffix not in EXTENSIONS:
        suffix = ".jpg"

    response = requests.get(url, timeout=45)
    response.raise_for_status()
    digest = hashlib.sha1(response.content).hexdigest()[:10]
    candidate = output_dir / f"{prefix}_{index:03d}_{digest}{suffix}"
    candidate.write_bytes(response.content)

    try:
        with Image.open(candidate) as image:
            image.verify()
    except Exception:
        candidate.unlink(missing_ok=True)
        return None

    return candidate


def count_images(folder: Path) -> int:
    return sum(1 for path in folder.iterdir() if path.suffix.lower() in EXTENSIONS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download foto asli sampah dari Wikimedia Commons.")
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--delay", type=float, default=0.2)
    args = parser.parse_args()

    DATASET_DIR.mkdir(exist_ok=True)
    report = {}

    for class_name, queries in CLASSES.items():
        output_dir = DATASET_DIR / class_name
        output_dir.mkdir(parents=True, exist_ok=True)
        existing = count_images(output_dir)
        saved = existing
        seen_titles = set()
        prefix = safe_slug(class_name)

        print(f"\n[{class_name}] existing={existing}, target={args.per_class}")
        for query in queries:
            if saved >= args.per_class:
                break
            print(f"  search: {query}")
            try:
                pages = commons_search(query, limit=50)
            except Exception as exc:
                print(f"  search failed: {exc}")
                continue

            for page in pages:
                if saved >= args.per_class:
                    break
                title = page.get("title", "")
                if title in seen_titles or not is_usable(page):
                    continue
                seen_titles.add(title)
                try:
                    result = download_image(page, output_dir, prefix, saved + 1)
                except Exception as exc:
                    print(f"    skip {title}: {exc}")
                    continue
                if result:
                    saved += 1
                    print(f"    saved {result.name}")
                    time.sleep(args.delay)

        report[class_name] = {
            "target": args.per_class,
            "count": count_images(output_dir),
            "queries": queries,
        }

    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReport: {REPORT_PATH}")


if __name__ == "__main__":
    main()
