"""Préparation du jeu de données : recadrage 512x512, déduplication, découpage train/test.

Usage : python -m lora_zellige.data_prepare --config configs/data.yaml
Entrées : data/raw/ + data/raw/metadata.csv + data/selection.txt (sélection manuelle)
Sorties : data/processed/{train,test}/, data/processed/split.csv, docs/licences.csv
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import imagehash
import pandas as pd
import yaml
from PIL import Image, ImageOps


def center_square(img: Image.Image, size: int) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    return ImageOps.fit(img, (size, size), method=Image.LANCZOS, centering=(0.5, 0.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--selection", default="data/selection.txt")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    pcfg, raw = cfg["prepare"], Path(cfg["collect"]["raw_dir"])

    selected = [
        line.strip()
        for line in Path(args.selection).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    meta = pd.read_csv(raw / "metadata.csv").set_index("file")

    kept: list[tuple[str, imagehash.ImageHash, Image.Image]] = []
    for name in selected:
        img = center_square(Image.open(raw / name), pcfg["resolution"])
        h = imagehash.phash(img)
        twin = next((n for n, h2, _ in kept if h - h2 <= pcfg["phash_max_distance"]), None)
        if twin:
            print(f"quasi-doublon écarté : {name} ~ {twin}")
            continue
        kept.append((name, h, img))

    names = [n for n, _, _ in kept]
    rng = random.Random(pcfg["seed"])
    test = set(rng.sample(names, pcfg["test_size"]))

    out = Path(pcfg["processed_dir"])
    for split in ("train", "test"):
        (out / split).mkdir(parents=True, exist_ok=True)
        for old in (out / split).glob("*.png"):
            old.unlink()

    rows = []
    for name, _, img in kept:
        split = "test" if name in test else "train"
        stem = Path(name).stem
        img.save(out / split / f"{stem}.png")
        rows.append({"file_name": f"{stem}.png", "split": split, "source_file": name})
    split_df = pd.DataFrame(rows).sort_values(["split", "file_name"])
    split_df.to_csv(out / "split.csv", index=False)

    captions_path = Path("data/captions.csv")
    if captions_path.exists():
        captions = pd.read_csv(captions_path).set_index("file_name")["text"]
        for split in ("train", "test"):
            lines = [
                json.dumps({"file_name": f, "text": captions[f]}, ensure_ascii=False)
                for f in split_df.loc[split_df["split"] == split, "file_name"]
            ]
            (out / split / "metadata.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    licences = meta.loc[names, ["title", "author", "license", "license_url", "source_url"]]
    licences = licences.reset_index().rename(columns={"file": "source_file"})
    licences = licences.merge(split_df[["source_file", "file_name", "split"]], on="source_file")
    Path("docs").mkdir(exist_ok=True)
    licences.to_csv("docs/licences.csv", index=False, encoding="utf-8")

    print(f"{len(kept)} images : {len(kept) - len(test)} train, {len(test)} test")


if __name__ == "__main__":
    main()
