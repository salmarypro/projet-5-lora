"""Comparaison de plusieurs runs évalués avec le même protocole (baseline, LoRA...).

Usage :
    python -m lora_zellige.compare --config configs/baseline.yaml --runs baseline r8_s500 --name phase3

Sorties :
    results/tables/comparison_<name>.csv           métriques par catégorie, coût de génération
    results/figures/comparison_<name>_<cat>.jpg    planches côte à côte (seed fixe)
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from lora_zellige.generate import load_config  # noqa: E402
from lora_zellige.prompts import build_jobs, strip_trigger  # noqa: E402


def comparison_table(runs: list[str], tables: Path) -> pd.DataFrame:
    frames = []
    for run in runs:
        summary = pd.read_csv(tables / f"{run}_metrics_summary.csv")
        summary["run_name"] = run
        cost = json.loads((tables / f"{run}_cost.json").read_text(encoding="utf-8"))
        summary["gen_seconds_per_image"] = cost["seconds_per_image_mean"]
        summary["gen_peak_vram_gb"] = cost["peak_vram_gb"]
        summary["lora_scale"] = cost["lora_scale"]
        frames.append(summary)
    table = pd.concat(frames, ignore_index=True)
    table["run_name"] = pd.Categorical(table["run_name"], categories=runs, ordered=True)
    return table.sort_values(["category", "run_name"]).reset_index(drop=True)


def side_by_side(samples: Path, runs: list[str], category: str, seed: int, trigger: str,
                 out: Path) -> None:
    """Lignes = prompts ; colonnes = runs (+ image réelle pour test_captions)."""
    gens = {r: pd.read_csv(samples / r / "generations.csv") for r in runs}
    ref = gens[runs[0]]
    ref = ref[(ref["category"] == category) & (ref["seed"] == seed)].reset_index(drop=True)
    with_ref = ref["reference"].notna().any()
    ncols = len(runs) + int(with_ref)

    fig, axes = plt.subplots(len(ref), ncols, figsize=(2.3 * ncols + 3.2, 2.3 * len(ref)), squeeze=False)
    for r, row in ref.iterrows():
        for c, run in enumerate(runs):
            g = gens[run]
            match = g[(g["prompt_id"] == row["prompt_id"]) & (g["seed"] == seed)]
            axes[r, c].imshow(Image.open(samples / run / match["path"].iloc[0]))
            if r == 0:
                axes[r, c].set_title(run, fontsize=10)
        if with_ref:
            axes[r, -1].imshow(Image.open(row["reference"]))
            if r == 0:
                axes[r, -1].set_title("image réelle (test)", fontsize=10)
        axes[r, 0].set_ylabel(textwrap.fill(strip_trigger(row["prompt"], trigger), 32), fontsize=7,
                              rotation=0, ha="right", va="center")
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"{category} : seed {seed}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90, pil_kwargs={"quality": 85})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--name", required=True, help="suffixe des fichiers produits")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tables, figures = Path(cfg["output"]["tables_dir"]), Path(cfg["output"]["figures_dir"])
    samples = Path(cfg["output"]["samples_dir"])
    _, trigger = build_jobs(cfg["generation"]["prompts_file"])

    table = comparison_table(args.runs, tables)
    table.to_csv(tables / f"comparison_{args.name}.csv", index=False)
    cols = ["category", "run_name", "clip_t_mean", "style_sim_mean", "ref_sim_mean",
            "max_train_sim_mean", "seed_sim_mean", "gen_seconds_per_image"]
    print(table[cols].round(3).to_string(index=False))

    in_all_runs = set.intersection(*[
        set(pd.read_csv(samples / r / "generations.csv")["category"]) for r in args.runs
    ])
    for cat in [c for c in table["category"].unique() if c in in_all_runs]:
        out = figures / f"comparison_{args.name}_{cat}.jpg"
        side_by_side(samples, args.runs, cat, args.seed, trigger, out)
        print(f"figure : {out}")


if __name__ == "__main__":
    main()
