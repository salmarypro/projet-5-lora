# Projet 5 : adapter un modèle texte-image avec LoRA

Spécialiser un modèle texte-image existant (Stable Diffusion 1.5) sur un domaine précis,
le **zellige marocain**, sans réentraîner tout le modèle, grâce à la méthode LoRA.
Le cahier des charges est dans [docs/Projet5_LoRA.md](docs/Projet5_LoRA.md).

## Objectifs

- Constituer un mini-jeu de 20 à 50 images libres de droits, légendées, en 512 × 512.
- Entraîner une première LoRA, puis comparer plusieurs rangs et plusieurs nombres d'étapes.
- Évaluer le respect du texte, le coût (temps, mémoire) et le surapprentissage.
- Fournir une démo : prompt, intensité de la LoRA réglable, comparaison avant/après.

## Avancement

| Phase | Contenu | État |
|---|---|---|
| 0 | Structure du dépôt et environnement | fait |
| 1 | Données : collecte, licences, légendes | fait (38 images : 30 train, 8 test) |
| 2 | Baseline (modèle sans LoRA) | à faire |
| 3 | Première LoRA | à faire |
| 4 | Grille d'expériences (rangs, étapes) | à faire |
| 5 | Évaluation | à faire |
| 6 | Démo | à faire |
| 7 | Rapport, fiche modèle, éthique | à faire |

## Organisation du dépôt

```
├── README.md        Présentation, installation, lancement, résultats
├── notebooks/       Notebooks numérotés : données, baseline, modèle, évaluation, démo
├── src/             Code réutilisable (package lora_zellige)
├── configs/         Paramètres des expériences (un YAML par run)
├── data/            Script de téléchargement et fiche des données (sans données lourdes)
├── results/         Figures, tableaux et exemples générés
├── demo/            Application et courte vidéo
├── report/          Rapport final
├── docs/            Cahier des charges, licences, fiche modèle, éthique
└── tests/           Tests du code de src/
```

## Installation

Prérequis : Python 3.10 ou 3.11, un GPU NVIDIA avec 8 Go de VRAM ou plus
(ou Google Colab / Kaggle).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# Installer d'abord PyTorch adapté à votre CUDA : https://pytorch.org/get-started/locally/
pip install -r requirements.txt
pip install -e .
```

## Lancement

Pas de GPU local : la préparation des données se fait sur CPU, l'entraînement et
l'évaluation sur Google Colab ou Kaggle (GPU T4).

```bash
# Données (CPU, local) — voir data/DATASET_CARD.md
set PYTHONPATH=src
python -m lora_zellige.data_collect --config configs/data.yaml
python -m lora_zellige.data_prepare --config configs/data.yaml
```

Les commandes d'entraînement, d'évaluation et de démo seront ajoutées au fil des phases.

## Résultats principaux

À compléter après la phase 5.

## Conventions de travail

- Pas de fichiers lourds dans Git (voir `.gitignore`).
- Commits fréquents, préfixés par la nature du travail :
  `data:`, `train:`, `eval:`, `demo:`, `docs:`, `chore:`.
- Les tâches sont réparties par issues, et chaque membre contribue de façon visible.
- Chaque expérience est décrite par un fichier de `configs/` et relançable à partir de lui.
