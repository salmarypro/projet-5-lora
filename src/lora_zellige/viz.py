"""Planches de visualisation des générations : une figure par catégorie de prompts.

Usage : python -m lora_zellige.viz --config configs/baseline.yaml [--run-name baseline]
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from lora_zellige.generate import load_config  # noqa: E402
from lora_zellige.prompts import build_jobs, strip_trigger  # noqa: E402


def category_grid(run_dir: Path, category: str, trigger: str, out: Path, title: str) -> None:
    """Lignes = prompts, colonnes = seeds (+ image réelle pour test_captions)."""
    gens = pd.read_csv(run_dir / "generations.csv")
    gens = gens[gens["category"] == category]
    prompts = list(dict.fromkeys(gens["prompt_id"]))
    seeds = sorted(gens["seed"].unique())
    with_ref = gens["reference"].notna().any()
    ncols = len(seeds) + int(with_ref)

    fig, axes = plt.subplots(len(prompts), ncols, figsize=(2.2 * ncols + 3.2, 2.2 * len(prompts)),
                             squeeze=False)
    for r, pid in enumerate(prompts):
        rows = gens[gens["prompt_id"] == pid].set_index("seed")
        for c, seed in enumerate(seeds):
            axes[r, c].imshow(Image.open(run_dir / rows.loc[seed, "path"]))
            if r == 0:
                axes[r, c].set_title(f"seed {seed}", fontsize=9)
        if with_ref:
            axes[r, -1].imshow(Image.open(rows["reference"].iloc[0]))
            if r == 0:
                axes[r, -1].set_title("image réelle (test)", fontsize=9)
        label = textwrap.fill(strip_trigger(rows["prompt"].iloc[0], trigger), 32)
        axes[r, 0].set_ylabel(label, fontsize=7, rotation=0, ha="right", va="center")
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / fig.get_figheight()))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90, pil_kwargs={"quality": 85})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--run-name")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_name = args.run_name or cfg["run_name"]
    run_dir = Path(cfg["output"]["samples_dir"]) / run_name
    _, trigger = build_jobs(cfg["generation"]["prompts_file"])

    categories = pd.read_csv(run_dir / "generations.csv")["category"].unique()
    for cat in categories:
        out = Path(cfg["output"]["figures_dir"]) / f"{run_name}_{cat}.jpg"
        category_grid(run_dir, cat, trigger, out, f"{run_name} : {cat}")
        print(f"figure : {out}")


if __name__ == "__main__":
    main()
