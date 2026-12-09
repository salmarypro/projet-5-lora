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
| 2 | Baseline (modèle sans LoRA) | fait |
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
# 1. Données (CPU) : retélécharge exactement les 38 images retenues, puis les prépare
python -m lora_zellige.data_collect --from-selection data/selection.txt
python -m lora_zellige.data_prepare

# 2. Baseline (GPU) : générations, métriques, planches
python -m lora_zellige.generate --config configs/baseline.yaml
python -m lora_zellige.metrics  --config configs/baseline.yaml
python -m lora_zellige.viz      --config configs/baseline.yaml
```

Sur Colab, tout est enchaîné dans [notebooks/02_baseline.ipynb](notebooks/02_baseline.ipynb).
Les mêmes commandes, avec `--lora-path` et `--lora-scale`, évaluent chaque LoRA.

### Protocole d'évaluation (commun à toutes les expériences)

| Catégorie de prompts | Rôle |
|---|---|
| `in_domain` (5) | scènes de zellige absentes de l'entraînement |
| `transfer` (5) | style zellige sur des objets nouveaux (généralisation) |
| `out_of_domain` (4) | sans jeton déclencheur : vérifie que le modèle n'est pas dégradé |
| `test_captions` (8) | légendes des 8 images de test, comparées aux vraies images |

Chaque prompt est généré avec 3 seeds fixes. Métriques : `clip_t` (respect du texte),
`style_sim` et `ref_sim` (style, généralisation), `max_train_sim` (mémorisation),
`seed_sim` (diversité), temps par image et VRAM maximale (coût).

### Tests

```bash
pytest                                                          # tests unitaires
python -m lora_zellige.generate --config tests/smoke.yaml --limit 3   # chaîne complète sur CPU,
python -m lora_zellige.metrics  --config tests/smoke.yaml             # modèles miniatures
```

## Résultats principaux

### Baseline (Stable Diffusion 1.5 sans LoRA, Tesla T4)

| Catégorie | Respect du texte (`clip_t`) | Style zellige (`style_sim`) |
|---|---|---|
| Dans le domaine | 28.4 | 0.52 |
| Transfert | 28.2 | 0.22 |
| Hors domaine | 26.2 | 0.01 |
| Légendes de test | 28.7 | 0.50 (`ref_sim` 0.50) |

Coût : 4,07 s par image, 3,18 Go de VRAM. Le modèle de base produit des carreaux peints
génériques (azulejo bleu et blanc, grilles carrées) et non des mosaïques taillées à rosaces
étoilées : c'est l'écart que la LoRA doit combler. Détails et planches :
[notebooks/02_baseline.ipynb](notebooks/02_baseline.ipynb), `results/figures/baseline_*.jpg`.

Les résultats des LoRA seront ajoutés après les phases 3 à 5.

## Conventions de travail

- Pas de fichiers lourds dans Git (voir `.gitignore`).
- Commits fréquents, préfixés par la nature du travail :
  `data:`, `train:`, `eval:`, `demo:`, `docs:`, `chore:`.
- Les tâches sont réparties par issues, et chaque membre contribue de façon visible.
- Chaque expérience est décrite par un fichier de `configs/` et relançable à partir de lui.
