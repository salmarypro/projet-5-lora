"""Grille d'expériences (phase 4) : entraîne puis évalue plusieurs LoRA, et les compare.

Usage :
    python -m lora_zellige.grid --config configs/grid_phase4.yaml [--backup DOSSIER]

Reprise : un entraînement ou une évaluation déjà terminés ne sont pas refaits. Avec --backup
(dossier Google Drive sur Colab), chaque résultat est copié dès qu'il est prêt, puis restauré au
lancement suivant : si la session est coupée, il suffit de relancer la même commande.

Un run d'évaluation s'appelle grid_r<rang>_s<étapes> ; ses poids viennent de la sauvegarde
step_<étapes> de l'entraînement de ce rang (LR constante : équivaut à un run de cette longueur).

Sorties :
    results/tables/<nom>_summary.csv        une ligne par LoRA : coût, perte de validation, métriques
    results/figures/<nom>_courbes.png       métriques selon le rang et selon le nombre d'étapes
    results/figures/<nom>_validation.png    pertes de validation superposées
    + les sorties de train, generate, metrics et viz pour chaque run
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

# (métrique, catégorie, titre) : les quatre questions de la phase 4
CURVES = [
    ("style_sim", "in_domain", "Style (dans le domaine)"),
    ("ref_sim", "test_captions", "Proximité aux images de test"),
    ("clip_t", "in_domain", "Respect du texte (dans le domaine)"),
    ("max_train_sim", "in_domain", "Proximité max. à l'entraînement (copie)"),
]


def read_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def call(module: str, *args: str) -> None:
    print(f"\n>>> {module} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-m", f"lora_zellige.{module}", *args], check=True)


def eval_name(rank: int, step: int) -> str:
    return f"grid_r{rank}_s{step}"


class Grid:
    def __init__(self, cfg: dict, backup: Path | None):
        self.name, self.backup = cfg["name"], backup
        self.eval_config = cfg["eval_config"]
        out = read_yaml(self.eval_config)["output"]
        self.samples, self.tables, self.figures = (
            Path(out[k]) for k in ("samples_dir", "tables_dir", "figures_dir"))
        self.trainings = []
        for item in cfg["trainings"]:
            tcfg = read_yaml(item["config"])
            if tcfg["lora"]["alpha"] != tcfg["lora"]["rank"]:
                raise ValueError(f"{item['config']} : alpha doit être égal au rang")
            allowed = set(tcfg["logging"]["save_steps"]) | {tcfg["train"]["max_steps"]}
            if missing := set(item["eval_steps"]) - allowed:
                raise ValueError(f"{item['config']} : pas de sauvegarde aux étapes {sorted(missing)}")
            self.trainings.append({"config": item["config"], "eval_steps": item["eval_steps"],
                                   "run": tcfg["run_name"], "rank": tcfg["lora"]["rank"],
                                   "max_steps": tcfg["train"]["max_steps"],
                                   "weights": Path(tcfg["output"]["dir"], tcfg["run_name"])})

    # ------------------------------------------------------------------ sauvegarde
    def files_of(self, run: str) -> list[Path]:
        return [*self.tables.glob(f"{run}_*"), *self.figures.glob(f"{run}_*")]

    def save(self, run: str, *folders: Path) -> None:
        if not self.backup:
            return
        for src in self.files_of(run):
            dst = self.backup / src
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        for folder in folders:
            shutil.copytree(folder, self.backup / folder, dirs_exist_ok=True)

    def restore(self) -> None:
        if self.backup and self.backup.exists():
            shutil.copytree(self.backup, Path("."), dirs_exist_ok=True)
            print(f"résultats déjà obtenus restaurés depuis {self.backup}")

    # ------------------------------------------------------------------ exécution
    def train(self, t: dict) -> None:
        weights = [t["weights"] / f"step_{s}" / "pytorch_lora_weights.safetensors"
                   for s in t["eval_steps"]]
        if (self.tables / f"{t['run']}_train.json").exists() and all(w.exists() for w in weights):
            print(f"{t['run']} : déjà entraîné")
            return
        call("train", "--config", t["config"])
        self.save(t["run"], t["weights"])

    def evaluate(self, run: str, lora: Path) -> None:
        if (self.tables / f"{run}_metrics_summary.csv").exists() and self.has_samples(run):
            print(f"{run} : déjà évalué")
            return
        common = ["--config", self.eval_config, "--run-name", run]
        call("generate", *common, "--lora-path", str(lora), "--lora-scale", "1.0")
        call("metrics", *common)
        call("viz", *common)
        self.save(run, self.samples / run)

    def has_samples(self, run: str) -> bool:
        return (self.samples / run / "generations.csv").exists()

    def baseline_samples(self) -> None:
        """Régénère les images de la baseline pour les planches, sans toucher au coût versionné."""
        if self.has_samples("baseline"):
            return
        cost = self.tables / "baseline_cost.json"
        before = cost.read_bytes()
        call("generate", "--config", self.eval_config)
        cost.write_bytes(before)
        if self.backup:
            shutil.copytree(self.samples / "baseline", self.backup / self.samples / "baseline",
                            dirs_exist_ok=True)

    # ------------------------------------------------------------------ bilan
    def summary(self) -> pd.DataFrame:
        rows = [{"run_name": "baseline", "rank": 0, "steps": 0, **self.metrics_of("baseline")}]
        for t in self.trainings:
            info = json.loads((self.tables / f"{t['run']}_train.json").read_text(encoding="utf-8"))
            val = pd.read_csv(self.tables / f"{t['run']}_loss.csv").set_index("step")["val_loss"]
            for step in t["eval_steps"]:
                run = eval_name(t["rank"], step)
                rows.append({
                    "run_name": run, "rank": t["rank"], "steps": step,
                    "trainable_params": info["trainable_params"],
                    "adapter_size_mb": info["adapter_size_mb"][str(step)],
                    "train_seconds": round(info["seconds_per_step"] * step, 1),
                    "train_peak_vram_gb": info["peak_vram_gb"],
                    "val_loss": val.loc[step], "val_loss_change_pct": 100 * (val.loc[step] / val.loc[0] - 1),
                    **self.metrics_of(run),
                })
        return pd.DataFrame(rows)

    def metrics_of(self, run: str) -> dict:
        table = pd.read_csv(self.tables / f"{run}_metrics_summary.csv").set_index("category")
        return {f"{m}_{c}": table.loc[c, f"{m}_mean"] for c in table.index
                for m in ("clip_t", "style_sim", "ref_sim", "max_train_sim", "seed_sim")
                if pd.notna(table.loc[c, f"{m}_mean"])}

    def plot_curves(self, df: pd.DataFrame, out: Path) -> None:
        """Ligne du haut : effet du rang (une courbe par nombre d'étapes commun à tous les rangs).
        Ligne du bas : effet du nombre d'étapes (une courbe par rang)."""
        base, lora = df.iloc[0], df.iloc[1:]
        per_step = lora.groupby("steps")["rank"].nunique()
        common = per_step[per_step == lora["rank"].nunique()].index
        fig, axes = plt.subplots(2, len(CURVES), figsize=(3.6 * len(CURVES), 6.4), squeeze=False)
        for c, (metric, category, title) in enumerate(CURVES):
            col = f"{metric}_{category}"
            for step in common:
                g = lora[lora["steps"] == step].sort_values("rank")
                axes[0, c].plot(g["rank"], g[col], "o-", label=f"{step} étapes")
            for rank, g in lora.groupby("rank"):
                g = g.sort_values("steps")
                axes[1, c].plot(g["steps"], g[col], "o-", label=f"rang {rank}")
            axes[0, c].set_xscale("log", base=2)
            axes[0, c].set_xticks(sorted(lora["rank"].unique()), sorted(lora["rank"].unique()))
            axes[0, c].set_xlabel("rang")
            axes[1, c].set_xlabel("étapes")
            axes[0, c].set_title(title, fontsize=9)
            for ax in axes[:, c]:
                ax.axhline(base[col], color="0.4", ls="--", lw=1, label="baseline")
        axes[0, 0].legend(fontsize=7)
        axes[1, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out, dpi=110)
        plt.close(fig)

    def plot_validation(self, out: Path) -> None:
        fig, ax = plt.subplots(figsize=(8, 4))
        for t in self.trainings:
            val = pd.read_csv(self.tables / f"{t['run']}_loss.csv").dropna(subset=["val_loss"])
            ax.plot(val["step"], val["val_loss"], lw=1.3, label=f"rang {t['rank']}")
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_xlabel("étape")
        ax.set_ylabel("perte de validation (MSE, 8 images de test)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out, dpi=110)
        plt.close(fig)

    def report(self) -> None:
        df = self.summary()
        self.figures.mkdir(parents=True, exist_ok=True)
        df.round(5).to_csv(self.tables / f"{self.name}_summary.csv", index=False)
        self.plot_curves(df, self.figures / f"{self.name}_courbes.png")
        self.plot_validation(self.figures / f"{self.name}_validation.png")
        print(df.round(3).to_string(index=False))

        # planches : un tableau par nombre d'étapes commun (effet du rang), un par rang (effet des étapes)
        groups = {f"{self.name}_s{s}": g for s, g in df.iloc[1:].groupby("steps")}
        groups |= {f"{self.name}_r{r}": g for r, g in df.iloc[1:].groupby("rank")}
        for name, g in groups.items():
            if len(g) > 2:
                runs = g.sort_values(["rank", "steps"])["run_name"]
                call("compare", "--config", self.eval_config, "--runs", "baseline", *runs, "--name", name)
        self.save(self.name)
        self.save(f"comparison_{self.name}")

    def run(self) -> None:
        self.restore()
        self.baseline_samples()
        for t in self.trainings:
            self.train(t)
            for step in t["eval_steps"]:
                self.evaluate(eval_name(t["rank"], step), t["weights"] / f"step_{step}")
        self.report()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/grid_phase4.yaml")
    parser.add_argument("--backup", type=Path, help="dossier où copier les résultats au fur et à mesure")
    args = parser.parse_args()
    Grid(read_yaml(args.config), args.backup).run()


if __name__ == "__main__":
    main()
