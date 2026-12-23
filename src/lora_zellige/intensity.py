"""Phase 5 : effet de l'intensité de la LoRA (échelle de l'adaptateur) sur la LoRA retenue.

Usage :
    python -m lora_zellige.intensity --selection results/tables/phase5_selection.json \
        [--scales 0.25 0.5 0.75 1.0 1.25 1.5] [--backup DOSSIER]

Chaque intensité est évaluée avec le protocole complet (66 images). L'intensité 0 correspond à
la baseline, déjà évaluée. Reprise : une intensité déjà évaluée n'est pas refaite ; avec --backup,
les résultats sont copiés au fur et à mesure (Google Drive sur Colab).

Sorties :
    results/tables/intensity.csv          métriques par intensité
    results/figures/intensity_courbes.png style, respect du texte et fuite selon l'intensité
    results/figures/intensity_planche.jpg mêmes prompts et graine, intensité croissante
"""

from __future__ import annotations

import argparse
import json
import shutil
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from lora_zellige.generate import load_config  # noqa: E402
from lora_zellige.grid import call  # noqa: E402
from lora_zellige.prompts import build_jobs, strip_trigger  # noqa: E402

CURVES = [
    ("style_sim", "in_domain", "Style (dans le domaine)"),
    ("style_sim", "transfer", "Style (transfert)"),
    ("ref_sim", "test_captions", "Proximité aux images de test"),
    ("clip_t", "in_domain", "Respect du texte (dans le domaine)"),
    ("clip_t", "out_of_domain", "Respect du texte (hors domaine)"),
    ("style_sim", "out_of_domain", "Fuite de style (hors domaine)"),
]
# la grille a montré une baisse de clip_t hors domaine et de la diversité aux fortes capacités :
# le balayage vérifie si une intensité réduite les corrige
STRIP_PROMPTS = ["in_domain_00", "in_domain_02", "transfer_00", "transfer_02", "out_of_domain_00"]


def run_name(scale: float) -> str:
    return f"intensity_x{round(scale * 100):03d}"


def metrics_row(tables: Path, run: str, scale: float) -> dict:
    t = pd.read_csv(tables / f"{run}_metrics_summary.csv").set_index("category")
    row = {"scale": scale, "run_name": run}
    for metric, category, _ in CURVES:
        row[f"{metric}_{category}"] = t.loc[category, f"{metric}_mean"]
    row["max_train_sim_in_domain"] = t.loc["in_domain", "max_train_sim_mean"]
    row["seed_sim_in_domain"] = t.loc["in_domain", "seed_sim_mean"]
    return row


def plot_curves(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    for ax, (metric, category, title) in zip(axes.flat, CURVES):
        ax.plot(df["scale"], df[f"{metric}_{category}"], "o-")
        ax.axvline(1.0, color="0.6", ls=":", lw=1)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("intensité de la LoRA (0 = baseline)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_strip(samples: Path, runs: list[tuple[float, str]], trigger: str, out: Path,
               seed: int = 0) -> None:
    gens = {run: pd.read_csv(samples / run / "generations.csv").set_index(["prompt_id", "seed"])
            for _, run in runs}
    fig, axes = plt.subplots(len(STRIP_PROMPTS), len(runs),
                             figsize=(2.1 * len(runs) + 2.8, 2.1 * len(STRIP_PROMPTS)), squeeze=False)
    for r, pid in enumerate(STRIP_PROMPTS):
        for c, (scale, run) in enumerate(runs):
            row = gens[run].loc[(pid, seed)]
            axes[r, c].imshow(Image.open(samples / run / row["path"]))
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(f"intensité {scale:.2f}", fontsize=9)
        prompt = gens[runs[0][1]].loc[(pid, seed), "prompt"]
        axes[r, 0].set_ylabel(textwrap.fill(strip_trigger(prompt, trigger), 28), fontsize=7,
                              rotation=0, ha="right", va="center")
    fig.suptitle(f"Intensité de la LoRA : même prompt, graine {seed}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))
    fig.savefig(out, dpi=90, pil_kwargs={"quality": 85})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", default="results/tables/phase5_selection.json")
    parser.add_argument("--lora-path", help="remplace le chemin des poids de la sélection")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--scales", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    parser.add_argument("--backup", type=Path)
    args = parser.parse_args()

    selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    lora = args.lora_path or selection["weights"]
    cfg = load_config(args.config)
    tables, figures = Path(cfg["output"]["tables_dir"]), Path(cfg["output"]["figures_dir"])
    samples = Path(cfg["output"]["samples_dir"])
    _, trigger = build_jobs(cfg["generation"]["prompts_file"])

    if args.backup and args.backup.exists():
        shutil.copytree(args.backup, Path("."), dirs_exist_ok=True)

    if not (samples / "baseline" / "generations.csv").exists():   # images de la baseline (planche)
        cost = tables / "baseline_cost.json"
        before = cost.read_bytes()
        call("generate", "--config", args.config)
        cost.write_bytes(before)

    for scale in args.scales:
        run = run_name(scale)
        if (tables / f"{run}_metrics_summary.csv").exists() and (samples / run / "generations.csv").exists():
            print(f"{run} : déjà évalué")
            continue
        common = ["--config", args.config, "--run-name", run]
        call("generate", *common, "--lora-path", lora, "--lora-scale", str(scale))
        call("metrics", *common)
        if args.backup:
            for src in [*tables.glob(f"{run}_*"), *(samples / run).rglob("*")]:
                if src.is_file():
                    dst = args.backup / src
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)

    runs = [(0.0, "baseline")] + [(s, run_name(s)) for s in sorted(args.scales)]
    df = pd.DataFrame([metrics_row(tables, run, s) for s, run in runs])
    df.insert(1, "lora", [""] + [lora] * len(args.scales))
    df.round(4).to_csv(tables / "intensity.csv", index=False)
    plot_curves(df, figures / "intensity_courbes.png")
    plot_strip(samples, runs, trigger, figures / "intensity_planche.jpg")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
