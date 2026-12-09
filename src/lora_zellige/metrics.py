"""Métriques automatiques sur un dossier de générations.

Métriques par image :
- clip_t        : score CLIP texte-image (100 x cosinus), sur le prompt sans jeton déclencheur.
                  Mesure le respect du texte.
- style_sim     : cosinus DINOv2 entre l'image et le centroïde des images d'entraînement.
                  Mesure la proximité avec le style zellige appris.
- ref_sim       : cosinus DINOv2 avec l'image de test réelle décrite par le prompt
                  (catégorie test_captions uniquement). Mesure la généralisation.
- max_train_sim : cosinus DINOv2 maximal avec une image d'entraînement.
                  Une valeur très haute signale une copie (mémorisation).
Par prompt :
- seed_sim      : cosinus DINOv2 moyen entre les images des différentes seeds.
                  Une valeur haute signale une perte de diversité.

Usage : python -m lora_zellige.metrics --config configs/baseline.yaml [--run-name baseline]
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

from lora_zellige.generate import load_config, pick_device
from lora_zellige.prompts import build_jobs, strip_trigger

METRICS = ["clip_t", "style_sim", "ref_sim", "max_train_sim", "seed_sim"]


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def mean_pairwise_cosine(emb: np.ndarray) -> float:
    """Cosinus moyen entre toutes les paires de vecteurs (déjà normalisés)."""
    pairs = list(combinations(range(len(emb)), 2))
    if not pairs:
        return float("nan")
    return float(np.mean([emb[i] @ emb[j] for i, j in pairs]))


def as_tensor(features) -> torch.Tensor:
    """transformers 4 renvoie un tenseur ; transformers 5 un objet dont pooler_output
    contient l'embedding déjà projeté."""
    return features if isinstance(features, torch.Tensor) else features.pooler_output


class Embedder:
    def __init__(self, clip_id: str, dino_id: str, device: str, batch_size: int = 16):
        self.device, self.bs = device, batch_size
        self.clip = CLIPModel.from_pretrained(clip_id).to(device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(clip_id)
        self.dino = AutoModel.from_pretrained(dino_id).to(device).eval()
        self.dino_proc = AutoImageProcessor.from_pretrained(dino_id)

    @torch.no_grad()
    def _batched(self, items, fn) -> np.ndarray:
        out = [fn(items[i:i + self.bs]) for i in range(0, len(items), self.bs)]
        return normalize(np.concatenate(out))

    def clip_images(self, paths: list[str]) -> np.ndarray:
        def fn(batch):
            imgs = [Image.open(p).convert("RGB") for p in batch]
            inputs = self.clip_proc(images=imgs, return_tensors="pt").to(self.device)
            return as_tensor(self.clip.get_image_features(**inputs)).float().cpu().numpy()
        return self._batched(paths, fn)

    def clip_texts(self, texts: list[str]) -> np.ndarray:
        def fn(batch):
            inputs = self.clip_proc(text=batch, return_tensors="pt", padding=True,
                                    truncation=True).to(self.device)
            return as_tensor(self.clip.get_text_features(**inputs)).float().cpu().numpy()
        return self._batched(texts, fn)

    def dino_images(self, paths: list[str]) -> np.ndarray:
        def fn(batch):
            imgs = [Image.open(p).convert("RGB") for p in batch]
            inputs = self.dino_proc(images=imgs, return_tensors="pt").to(self.device)
            return self.dino(**inputs).pooler_output.float().cpu().numpy()
        return self._batched(paths, fn)


def compute(run_dir: Path, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = cfg["evaluation"]
    gens = pd.read_csv(run_dir / "generations.csv")
    _, trigger = build_jobs(cfg["generation"]["prompts_file"])
    device, _ = pick_device()
    emb = Embedder(ev["clip_model"], ev["dino_model"], device)

    paths = [str(run_dir / p) for p in gens["path"]]
    train_paths = sorted(str(p) for p in Path(ev["train_dir"]).glob("*.png"))

    img_clip = emb.clip_images(paths)
    txt_clip = emb.clip_texts([strip_trigger(p, trigger) for p in gens["prompt"]])
    img_dino = emb.dino_images(paths)
    train_dino = emb.dino_images(train_paths)
    centroid = normalize(train_dino.mean(axis=0))

    gens["clip_t"] = np.clip(100 * (img_clip * txt_clip).sum(axis=1), 0, None)
    gens["style_sim"] = img_dino @ centroid
    gens["max_train_sim"] = (img_dino @ train_dino.T).max(axis=1)

    gens["ref_sim"] = np.nan
    has_ref = gens["reference"].notna()
    if has_ref.any():
        ref_dino = emb.dino_images(gens.loc[has_ref, "reference"].tolist())
        gens.loc[has_ref, "ref_sim"] = (img_dino[has_ref.to_numpy()] * ref_dino).sum(axis=1)

    gens["seed_sim"] = np.nan
    for _, idx in gens.groupby("prompt_id").groups.items():
        gens.loc[idx, "seed_sim"] = mean_pairwise_cosine(img_dino[list(idx)])

    summary = gens.groupby("category")[METRICS].agg(["mean", "std"]).round(4)
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    return gens, summary.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--run-name")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_name = args.run_name or cfg["run_name"]
    run_dir = Path(cfg["output"]["samples_dir"]) / run_name

    per_image, summary = compute(run_dir, cfg)
    tables = Path(cfg["output"]["tables_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(tables / f"{run_name}_metrics_per_image.csv", index=False)
    summary.insert(0, "run_name", run_name)
    summary.to_csv(tables / f"{run_name}_metrics_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
