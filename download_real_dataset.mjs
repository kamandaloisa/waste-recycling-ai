import { mkdir, readdir, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import path from "node:path";

const baseDir = process.cwd();
const datasetDir = path.join(baseDir, "dataset");
const commonsApi = "https://commons.wikimedia.org/w/api.php";
const extensions = new Set([".jpg", ".jpeg", ".png", ".webp"]);
const badWords = ["diagram", "icon", "logo", "map", "chart", "svg", "symbol"];

const classes = {
  Plastik: [
    "plastic bottle waste",
    "plastic bag waste",
    "plastic cup trash",
    "plastic packaging waste",
    "discarded plastic bottle",
  ],
  Kertas: [
    "waste paper",
    "old newspaper",
    "paper recycling",
    "discarded paper",
    "paper trash",
  ],
  Kardus: [
    "cardboard waste",
    "cardboard box recycling",
    "discarded cardboard",
    "corrugated cardboard waste",
    "cardboard trash",
  ],
  Kaleng_Logam: [
    "aluminium can waste",
    "tin can waste",
    "metal cans recycling",
    "discarded cans",
    "scrap metal waste",
  ],
  Kaca: [
    "glass bottle waste",
    "glass recycling",
    "discarded glass bottle",
    "broken glass waste",
    "glass jar waste",
  ],
  Organik: [
    "food waste",
    "fruit peel waste",
    "vegetable waste",
    "organic waste",
    "compost food scraps",
  ],
};

function argValue(name, fallback) {
  const index = process.argv.indexOf(name);
  if (index === -1 || index + 1 >= process.argv.length) return fallback;
  return Number(process.argv[index + 1]);
}

function slug(text) {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 80);
}

async function countImages(folder) {
  try {
    const files = await readdir(folder);
    return files.filter((file) => extensions.has(path.extname(file).toLowerCase())).length;
  } catch {
    return 0;
  }
}

async function searchCommons(query, limit = 50) {
  const params = new URLSearchParams({
    action: "query",
    format: "json",
    generator: "search",
    gsrsearch: `filetype:bitmap ${query}`,
    gsrnamespace: "6",
    gsrlimit: String(limit),
    prop: "imageinfo",
    iiprop: "url|mime|size",
    iiurlwidth: "900",
    origin: "*",
  });
  const response = await fetch(`${commonsApi}?${params}`, {
    headers: { "User-Agent": "Codex waste recycling student project" },
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const data = await response.json();
  return Object.values(data.query?.pages ?? {});
}

function usable(page) {
  const title = decodeURIComponent(page.title ?? "").toLowerCase();
  if (badWords.some((word) => title.includes(word))) return false;
  const info = page.imageinfo?.[0] ?? {};
  const width = Number(info.width ?? 0);
  const height = Number(info.height ?? 0);
  return String(info.mime ?? "").startsWith("image/") && width >= 250 && height >= 250;
}

async function download(page, folder, prefix, index) {
  const info = page.imageinfo[0];
  const url = info.thumburl || info.url;
  const response = await fetch(url, {
    headers: { "User-Agent": "Codex waste recycling student project" },
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.length < 10_000) return null;
  const hash = createHash("sha1").update(buffer).digest("hex").slice(0, 10);
  let ext = path.extname(page.title ?? "").toLowerCase();
  if (!extensions.has(ext)) ext = ".jpg";
  const target = path.join(folder, `${prefix}_${String(index).padStart(3, "0")}_${hash}${ext}`);
  await writeFile(target, buffer);
  return target;
}

async function main() {
  const perClass = argValue("--per-class", 50);
  const delayMs = argValue("--delay-ms", 200);
  const report = {};
  await mkdir(datasetDir, { recursive: true });

  for (const [className, queries] of Object.entries(classes)) {
    const folder = path.join(datasetDir, className);
    await mkdir(folder, { recursive: true });
    let saved = await countImages(folder);
    const seen = new Set();
    const prefix = slug(className);

    console.log(`\n[${className}] existing=${saved}, target=${perClass}`);
    for (const query of queries) {
      if (saved >= perClass) break;
      console.log(`  search: ${query}`);
      let pages = [];
      try {
        pages = await searchCommons(query, 50);
      } catch (error) {
        console.log(`  search failed: ${error.message}`);
        continue;
      }

      for (const page of pages) {
        if (saved >= perClass) break;
        if (seen.has(page.title) || !usable(page)) continue;
        seen.add(page.title);
        try {
          const result = await download(page, folder, prefix, saved + 1);
          if (result) {
            saved += 1;
            console.log(`    saved ${path.basename(result)}`);
            await new Promise((resolve) => setTimeout(resolve, delayMs));
          }
        } catch (error) {
          console.log(`    skip ${page.title}: ${error.message}`);
        }
      }
    }

    report[className] = {
      target: perClass,
      count: await countImages(folder),
      queries,
    };
  }

  await writeFile(path.join(datasetDir, "download_report.json"), JSON.stringify(report, null, 2), "utf8");
  console.log("\nReport:", path.join(datasetDir, "download_report.json"));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
