"""Phase 5 : analyse de la grille (rang x étapes) et choix de la LoRA retenue. Tourne sur CPU.

Usage : python -m lora_zellige.analysis --summary results/tables/phase4_summary.csv --name phase5

Règle de choix (fixée avant de regarder les résultats, pour éviter de choisir « à l'œil ») :
parmi les LoRA qui respectent les trois garde-fous ci-dessous, retenir celle qui maximise le
gain de style moyen (style_sim dans le domaine et sur les légendes de test, plus ref_sim) ;
à gain quasi égal (écart < 0,01), préférer la moins coûteuse à entraîner.

Garde-fous (écarts à la baseline) :
- respect du texte : clip_t dans le domaine ne baisse pas de plus de 1,5 point ;
- pas de fuite : style_sim hors domaine (sans jeton) n'augmente pas de plus de 0,05 ;
- pas de copie : max_train_sim dans le domaine n'augmente pas de plus de 0,15.

Sorties :
    results/tables/<name>_overfitting.csv    signaux de surapprentissage par LoRA
    results/tables/<name>_selection.json     LoRA retenue, garde-fous, classement
    results/figures/<name>_pareto.png        coût / gain de style et style / respect du texte
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GUARDS = {
    "clip_t_in_domain": ("min_delta", -1.5),
    "style_sim_out_of_domain": ("max_delta", 0.05),
    "max_train_sim_in_domain": ("max_delta", 0.15),
}
STYLE_COLS = ["style_sim_in_domain", "style_sim_test_captions", "ref_sim_test_captions"]
TIE = 0.01


def with_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les écarts à la baseline (ligne run_name == 'baseline')."""
    base = df.set_index("run_name").loc["baseline"]
    out = df[df["run_name"] != "baseline"].copy()
    for col in [*STYLE_COLS, "style_sim_transfer", "clip_t_in_domain", "clip_t_out_of_domain",
                "style_sim_out_of_domain", "max_train_sim_in_domain", "seed_sim_in_domain"]:
        if col in df:
            out[f"d_{col}"] = out[col] - base[col]
    out["style_gain"] = out[[f"d_{c}" for c in STYLE_COLS]].mean(axis=1)
    return out.reset_index(drop=True)


def guard_status(d: pd.DataFrame) -> pd.DataFrame:
    status = pd.DataFrame(index=d.index)
    for col, (kind, limit) in GUARDS.items():
        delta = d[f"d_{col}"]
        status[f"ok_{col}"] = delta >= limit if kind == "min_delta" else delta <= limit
    status["all_ok"] = status.all(axis=1)
    return status


def pareto_mask(cost: pd.Series, gain: pd.Series) -> np.ndarray:
    """Vrai pour les points non dominés (coût plus faible ou égal ET gain plus grand ou égal)."""
    c, g = cost.to_numpy(), gain.to_numpy()
    mask = np.ones(len(c), dtype=bool)
    for i in range(len(c)):
        dominated = (c <= c[i]) & (g >= g[i]) & ((c < c[i]) | (g > g[i]))
        mask[i] = not dominated.any()
    return mask


def select(d: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """LoRA retenue selon la règle du module ; retourne aussi le classement complet."""
    ranked = d.join(guard_status(d)).sort_values("style_gain", ascending=False)
    ok = ranked[ranked["all_ok"]]
    if ok.empty:
        raise ValueError("aucune LoRA ne respecte les garde-fous : revoir l'entraînement")
    near_best = ok[ok["style_gain"] >= ok["style_gain"].max() - TIE]
    return near_best.sort_values("train_seconds").iloc[0], ranked


def overfitting_table(d: pd.DataFrame) -> pd.DataFrame:
    cols = ["run_name", "rank", "steps", "val_loss_change_pct", "d_max_train_sim_in_domain",
            "d_seed_sim_in_domain", "d_clip_t_in_domain", "d_clip_t_out_of_domain",
            "d_style_sim_out_of_domain"]
    return d[[c for c in cols if c in d]].sort_values(["rank", "steps"]).reset_index(drop=True)


def plot_pareto(d: pd.DataFrame, chosen: str, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    front = pareto_mask(d["train_seconds"], d["style_gain"])
    ranks = sorted(d["rank"].unique())
    colors = dict(zip(ranks, plt.cm.viridis(np.linspace(0.1, 0.85, len(ranks)))))

    ax = axes[0]
    for _, r in d.iterrows():
        ax.scatter(r["train_seconds"] / 60, r["style_gain"], s=30 + 12 * r["adapter_size_mb"],
                   color=colors[r["rank"]], edgecolor="black" if r["run_name"] == chosen else "none",
                   linewidth=1.8, zorder=3)
        ax.annotate(f"r{r['rank']}/{r['steps']}", (r["train_seconds"] / 60, r["style_gain"]),
                    fontsize=7, xytext=(4, 3), textcoords="offset points")
    f = d[front].sort_values("train_seconds")
    ax.plot(f["train_seconds"] / 60, f["style_gain"], "--", color="0.4", lw=1, label="front de Pareto")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("temps d'entraînement (min, T4)")
    ax.set_ylabel("gain de style moyen vs baseline")
    ax.set_title("Coût / gain de style (taille du point = taille de l'adaptateur)", fontsize=9)
    ax.legend(fontsize=8)

    ax = axes[1]
    for _, r in d.iterrows():
        ax.scatter(r["style_gain"], r["d_clip_t_in_domain"], color=colors[r["rank"]], s=40,
                   edgecolor="black" if r["run_name"] == chosen else "none", linewidth=1.8, zorder=3)
        ax.annotate(f"r{r['rank']}/{r['steps']}", (r["style_gain"], r["d_clip_t_in_domain"]),
                    fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.axhline(GUARDS["clip_t_in_domain"][1], color="tab:red", ls="--", lw=1,
               label="garde-fou respect du texte")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_xlabel("gain de style moyen vs baseline")
    ax.set_ylabel("écart de clip_t dans le domaine")
    ax.set_title("Style / respect du texte (contour noir = LoRA retenue)", fontsize=9)
    ax.legend(fontsize=8)
    for rank in ranks:
        axes[1].scatter([], [], color=colors[rank], label=f"rang {rank}")
    axes[1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/tables/phase4_summary.csv")
    parser.add_argument("--name", default="phase5")
    parser.add_argument("--tables-dir", default="results/tables")
    parser.add_argument("--figures-dir", default="results/figures")
    args = parser.parse_args()

    d = with_deltas(pd.read_csv(args.summary))
    chosen, ranked = select(d)
    tables, figures = Path(args.tables_dir), Path(args.figures_dir)
    tables.mkdir(parents=True, exist_ok=True)

    overfitting_table(d).round(4).to_csv(tables / f"{args.name}_overfitting.csv", index=False)
    plot_pareto(d, chosen["run_name"], figures / f"{args.name}_pareto.png")

    selection = {
        "run_name": chosen["run_name"], "rank": int(chosen["rank"]), "steps": int(chosen["steps"]),
        "weights": f"outputs/r{int(chosen['rank'])}_s2000/step_{int(chosen['steps'])}",
        "style_gain": round(float(chosen["style_gain"]), 4),
        "rule": "max du gain de style moyen sous garde-fous ; à 0,01 près, la moins coûteuse",
        "guards": {k: {"type": v[0], "limit": v[1]} for k, v in GUARDS.items()},
        "ranking": ranked[["run_name", "style_gain", "d_clip_t_in_domain", "d_style_sim_out_of_domain",
                           "d_max_train_sim_in_domain", "train_seconds", "all_ok"]]
        .round(4).to_dict(orient="records"),
    }
    (tables / f"{args.name}_selection.json").write_text(
        json.dumps(selection, indent=2, ensure_ascii=False, default=lambda o: o.item()), encoding="utf-8")
    print(pd.DataFrame(selection["ranking"]).to_string(index=False))
    print(f"\nLoRA retenue : {selection['run_name']} ({selection['weights']})")


if __name__ == "__main__":
    main()
