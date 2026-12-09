"""Collecte d'images de zellige sur Wikimedia Commons avec leurs métadonnées de licence.

Usage : python -m lora_zellige.data_collect --config configs/data.yaml
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pandas as pd
import requests
import yaml

TAG_RE = re.compile(r"<[^>]+>")


def clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", TAG_RE.sub("", text or "")).strip()


def license_ok(name: str, allowed: list[str], excluded: list[str]) -> bool:
    low = name.lower()
    tokens = re.split(r"[\s\-_/]+", low)
    if any(e in tokens for e in excluded):
        return False
    return any(a in low for a in allowed)


def search(session: requests.Session, cfg: dict, query: str) -> list[dict]:
    """Retourne les pages de fichiers correspondant à la requête, avec imageinfo."""
    pages: list[dict] = []
    offset = 0
    while len(pages) < cfg["per_query_limit"]:
        params = {
            "action": "query", "format": "json", "generator": "search",
            "gsrsearch": query, "gsrnamespace": 6, "gsrlimit": 50, "gsroffset": offset,
            "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": cfg["download_width"],
        }
        data = session.get(cfg["api_url"], params=params, timeout=60).json()
        found = list(data.get("query", {}).get("pages", {}).values())
        if not found:
            break
        pages.extend(found)
        if "continue" not in data:
            break
        offset = data["continue"]["gsroffset"]
        time.sleep(1)
    return pages


def fetch_pageids(session: requests.Session, cfg: dict, pageids: list[str]) -> list[dict]:
    """Retourne les pages de fichiers désignées par leur identifiant (reconstitution exacte)."""
    pages: list[dict] = []
    for i in range(0, len(pageids), 50):
        params = {
            "action": "query", "format": "json", "pageids": "|".join(pageids[i:i + 50]),
            "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": cfg["download_width"],
        }
        data = session.get(cfg["api_url"], params=params, timeout=60).json()
        pages.extend(data.get("query", {}).get("pages", {}).values())
        time.sleep(1)
    return pages


def to_record(page: dict, cfg: dict) -> dict | None:
    info = (page.get("imageinfo") or [{}])[0]
    if info.get("mime") not in ("image/jpeg", "image/png"):
        return None
    if info.get("width", 0) < cfg["min_width"] or info.get("height", 0) < cfg["min_height"]:
        return None
    meta = info.get("extmetadata", {})
    licence = clean(meta.get("LicenseShortName", {}).get("value"))
    if not licence or not license_ok(licence, cfg["allowed_licenses"], cfg["excluded_licenses"]):
        return None
    title = page["title"].removeprefix("File:")
    return {
        "file": f"{page['pageid']}{Path(title).suffix.lower()}",
        "title": title,
        "author": clean(meta.get("Artist", {}).get("value")),
        "license": licence,
        "license_url": clean(meta.get("LicenseUrl", {}).get("value")),
        "source_url": info.get("descriptionurl", ""),
        "description": clean(meta.get("ImageDescription", {}).get("value"))[:300],
        "download_url": info.get("thumburl") or info.get("url"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument(
        "--from-selection", metavar="FICHIER",
        help="télécharge exactement les fichiers listés (ex. data/selection.txt) au lieu de chercher",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["collect"]

    raw = Path(cfg["raw_dir"])
    raw.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = cfg["user_agent"]

    records: dict[str, dict] = {}
    if args.from_selection:
        names = [
            line.strip() for line in Path(args.from_selection).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        for page in fetch_pageids(session, cfg, [Path(n).stem for n in names]):
            rec = to_record(page, cfg)
            if rec:
                records[rec["file"]] = rec
        missing = set(names) - set(records)
        if missing:
            print(f"Attention, fichiers introuvables ou exclus : {sorted(missing)}")
        print(f"{len(records)}/{len(names)} fichiers de la sélection retrouvés")
    else:
        for query in cfg["queries"]:
            pages = search(session, cfg, query)
            kept = 0
            for page in pages:
                rec = to_record(page, cfg)
                if rec and rec["file"] not in records:
                    records[rec["file"]] = rec
                    kept += 1
            print(f"{query!r}: {len(pages)} résultats, {kept} nouveaux retenus")

    for rec in records.values():
        dest = raw / rec["file"]
        if dest.exists():
            continue
        for attempt in range(4):
            resp = session.get(rec["download_url"], timeout=120)
            if resp.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            break
        time.sleep(1)

    table = pd.DataFrame(records.values()).drop(columns="download_url")
    table.to_csv(raw / "metadata.csv", index=False, encoding="utf-8")
    print(f"{len(table)} images téléchargées dans {raw}")


if __name__ == "__main__":
    main()
