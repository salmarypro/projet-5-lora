"""Construction du jeu de prompts d'évaluation, commun à toutes les expériences."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Job:
    """Une image à générer : un prompt, une seed, et éventuellement une image réelle associée."""

    prompt_id: str
    category: str
    prompt: str
    seed: int
    reference: str | None = None  # image de test correspondante (catégorie test_captions)

    @property
    def filename(self) -> str:
        return f"{self.prompt_id}_s{self.seed}.png"


def strip_trigger(prompt: str, trigger: str) -> str:
    """Retire le jeton déclencheur, inconnu de CLIP, avant le calcul du score texte-image."""
    trigger = trigger.strip()
    text = prompt.strip()
    if text.startswith(trigger):
        text = text[len(trigger):]
    return text.strip(" ,")


def build_jobs(prompts_file: str | Path, root: str | Path = ".") -> tuple[list[Job], str]:
    """Retourne la liste des générations à faire et le jeton déclencheur."""
    root = Path(root)
    cfg = yaml.safe_load(Path(root, prompts_file).read_text(encoding="utf-8"))
    trigger, seeds = cfg["trigger"], cfg["seeds"]

    jobs: list[Job] = []
    for category, spec in cfg["categories"].items():
        if "from_metadata" in spec:
            meta_path = Path(root, spec["from_metadata"])
            entries = [
                json.loads(line)
                for line in meta_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            items = [
                (Path(e["file_name"]).stem, e["text"], str(meta_path.parent / e["file_name"]))
                for e in entries
            ]
        else:
            items = [(f"{i:02d}", p, None) for i, p in enumerate(spec["prompts"])]

        for key, text, ref in items:
            prompt = trigger + text if spec.get("use_trigger") else text
            for seed in seeds:
                jobs.append(Job(f"{category}_{key}", category, prompt, seed, ref))
    return jobs, trigger
