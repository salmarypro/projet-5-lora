"""Retrouve les poids de la LoRA retenue (phase 5), ou la réentraîne s'ils sont introuvables.

Usage (Colab) :
    python -m lora_zellige.weights --drive /content/drive/MyDrive/projet-5-lora

Recherche, dans l'ordre : dans la session (outputs/...), dans la sauvegarde de la grille
(<drive>/phase4/outputs/...), puis n'importe où sous <drive>. Si rien n'est trouvé, la LoRA est
réentraînée avec sa configuration et sa graine (taux d'apprentissage constant : arrêter à N étapes
équivaut au run évalué), puis copiée dans <drive>/phase4/ pour les sessions suivantes.

Le chemin retenu est écrit dans outputs/selected_lora.txt.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from lora_zellige.grid import call

WEIGHTS_FILE = "pytorch_lora_weights.safetensors"


def candidates(rel: Path, drive: Path | None) -> list[Path]:
    paths = [rel]
    if drive:
        paths += [drive / "phase4" / rel, drive / rel]
        tail = Path(*rel.parts[-2:])                       # ex. r32_s2000/step_2000
        paths += sorted(p for p in drive.glob(f"**/{tail.as_posix()}") if p.is_dir())
    return paths


def find(rel: Path, drive: Path | None) -> Path | None:
    return next((p for p in candidates(rel, drive) if (p / WEIGHTS_FILE).exists()), None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", default="results/tables/phase5_selection.json")
    parser.add_argument("--drive", type=Path, help="dossier du projet dans Google Drive")
    parser.add_argument("--out", type=Path, default=Path("outputs/selected_lora.txt"))
    args = parser.parse_args()

    sel = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    rel = Path(sel["weights"])
    found = find(rel, args.drive)

    if found:
        print(f"poids trouvés : {found}")
    else:
        rank, steps = sel["rank"], sel["steps"]
        print(f"poids de {sel['run_name']} introuvables : réentraînement (rang {rank}, {steps} étapes)")
        call("train", "--config", f"configs/train_r{rank}_s2000.yaml",
             "--max-steps", str(steps), "--save-steps", str(steps))
        found = rel
        if args.drive:
            dst = args.drive / "phase4" / rel
            shutil.copytree(rel, dst, dirs_exist_ok=True)
            found = dst
            print(f"poids copiés dans Drive : {dst}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(str(found), encoding="utf-8")
    print(f"LoRA utilisée : {found}")


if __name__ == "__main__":
    main()
