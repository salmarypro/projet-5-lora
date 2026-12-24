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
| 3 | Première LoRA (rang 8, 500 étapes) | fait |
| 4 | Grille d'expériences (rangs, étapes) | fait |
| 5 | Évaluation : choix de la LoRA, compromis coût/qualité, intensité | fait (rang 32 / 2000 étapes, intensité recommandée 0,5) |
| 6 | Démo Gradio avant / après | prête ; vidéo à enregistrer |
| 7 | Rapport, fiche modèle, éthique | fait |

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

```bash
# 3. Entraînement d'une LoRA (GPU) : poids dans outputs/<run>/step_<n>/ (hors Git)
python -m lora_zellige.train --config configs/train_r8_s500.yaml

# 4. Évaluation de la LoRA avec le protocole de la baseline, puis comparaison
python -m lora_zellige.generate --config configs/baseline.yaml \
    --lora-path outputs/r8_s500/step_500 --lora-scale 1.0 --run-name r8_s500
python -m lora_zellige.metrics  --config configs/baseline.yaml --run-name r8_s500
python -m lora_zellige.compare  --config configs/baseline.yaml --runs baseline r8_s500 --name phase3

# 5. Grille d'expériences : rangs 4, 8, 16, 32 jusqu'à 2000 étapes (environ 3 h sur T4, reprise possible)
python -m lora_zellige.grid --config configs/grid_phase4.yaml

# 6. Évaluation finale : choix de la LoRA (CPU), puis balayage d'intensité (GPU)
python -m lora_zellige.analysis --summary results/tables/phase4_summary.csv --name phase5
python -m lora_zellige.intensity --selection results/tables/phase5_selection.json

# 7. Démo : prompt, intensité de la LoRA, comparaison avant / après (voir demo/README.md)
python demo/app.py --lora <dossier contenant pytorch_lora_weights.safetensors>
```

Sur Colab, chaque phase est enchaînée dans son notebook :
[02_baseline](notebooks/02_baseline.ipynb), [03_modele_lora](notebooks/03_modele_lora.ipynb),
[03b_grille](notebooks/03b_grille.ipynb), [04_evaluation](notebooks/04_evaluation.ipynb),
[05_demo](notebooks/05_demo.ipynb).

### Choix de la LoRA retenue

Règle fixée avant les résultats (`src/lora_zellige/analysis.py`) : gain de style moyen maximal,
sous trois garde-fous par rapport à la baseline (baisse de `clip_t` dans le domaine ≤ 1,5 point,
fuite de style hors domaine ≤ 0,05, hausse de `max_train_sim` ≤ 0,15) ; à 0,01 près, la LoRA la
moins coûteuse à entraîner.

### Entraînement LoRA : choix techniques

| Choix | Valeur | Raison |
|---|---|---|
| Modules adaptés | attention de l'UNet (`to_q`, `to_k`, `to_v`, `to_out.0`) | standard pour apprendre un style |
| Alpha | égal au rang | échelle constante : seule la capacité varie entre rangs |
| LR | 1e-4 constante, 25 étapes d'échauffement | une sauvegarde à N étapes vaut un run de N étapes |
| Perte | MSE pondérée Min-SNR (γ = 5) | convergence plus stable |
| Mémoire | latents et textes pré-calculés, fp16 + LoRA fp32, gradient checkpointing | tient sur un T4 (16 Go) |
| Validation | MSE sur les 8 images de test, bruit et pas de temps fixes | courbe comparable entre runs, détecte le surapprentissage |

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

Les écarts à la baseline sont calculés à prompt et seed identiques, avec un intervalle à 95 %
(bootstrap sur les prompts) : `results/tables/comparison_<nom>_paired.csv`.

### Tests

```bash
pytest                                                          # tests unitaires
python -m lora_zellige.generate --config tests/smoke.yaml --limit 3   # chaîne complète sur CPU,
python -m lora_zellige.metrics  --config tests/smoke.yaml             # modèles miniatures
python -m lora_zellige.train    --config tests/smoke_train.yaml       # entraînement LoRA sur CPU
# grille complète sur CPU : commandes dans tests/smoke_grid.yaml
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

### Première LoRA (rang 8, 500 étapes, Tesla T4)

| Mesure | Baseline | LoRA | Écart (intervalle à 95 %) |
|---|---|---|---|
| Style, dans le domaine (`style_sim`) | 0.52 | 0.58 | +0.06 [−0.02 ; +0.14] |
| Style, légendes de test (`style_sim`) | 0.50 | 0.57 | +0.07 [−0.01 ; +0.15] |
| Ressemblance aux images de test (`ref_sim`) | 0.50 | 0.52 | +0.02 [−0.05 ; +0.07] |
| Style, transfert (`style_sim`) | 0.22 | 0.22 | 0.00 [−0.05 ; +0.04] |
| Respect du texte, dans le domaine (`clip_t`) | 28.4 | 27.2 | −1.2 [−3.6 ; +1.6] |
| Style hors domaine, sans jeton (`style_sim`) | 0.01 | 0.01 | 0.00 [0.00 ; +0.01] |

Coût : 5 min 20 d'entraînement, 2,18 Go de VRAM, adaptateur de 6,1 Mo. Le style progresse
visiblement (pièces taillées, niches carrelées) mais modestement : ces écarts ne dépassent pas
nettement le bruit. Pas de fuite hors domaine ni de copie des images d'entraînement. La phase 4
teste donc des entraînements plus longs. Détails :
[notebooks/03_modele_lora.ipynb](notebooks/03_modele_lora.ipynb), `results/figures/comparison_phase3_*.jpg`.

### Grille : rang × nombre d'étapes (phase 4, Tesla T4)

| LoRA | Gain de style* | `clip_t` domaine | `clip_t` hors domaine | `seed_sim` | Validation | Entraînement | Taille |
|---|---|---|---|---|---|---|---|
| baseline | – | 28,4 | 26,2 | 0,48 | – | – | – |
| r8 / 250 | +0,042 | 28,2 | 26,9 | 0,55 | −0,05 % | 2,5 min | 6,1 Mo |
| r8 / 1000 | +0,069 | 27,8 | 26,9 | 0,66 | +0,52 % | 10 min | 6,1 Mo |
| r8 / 2000 | +0,068 | 27,2 | 26,2 | 0,70 | +1,14 % | 20 min | 6,1 Mo |
| r16 / 2000 | +0,081 | 27,5 | 26,6 | 0,80 | +1,36 % | 20 min | 12,2 Mo |
| r32 / 2000 | +0,106 | 27,8 | 24,6 | 0,79 | +1,85 % | 20 min | 24,4 Mo |

\* moyenne des écarts à la baseline de `style_sim` (domaine, légendes de test) et de `ref_sim`.
Tableau complet : `results/tables/phase4_summary.csv` ; figures : `results/figures/phase4_*.png`.

- **Étapes** : le style progresse jusqu'à 1000-2000 étapes, mais la validation est minimale vers
  150-550 étapes puis remonte, et la diversité entre graines chute : surapprentissage.
- **Rang** : sans effet net à 500 étapes ; à 2000 étapes, les rangs 16 et 32 donnent le plus de
  style mais aussi le plus de proximité aux images d'entraînement. Le rang 32 dégrade le respect
  du texte hors domaine (−1,6 point, au-delà du bruit).
- **Coût** : 0,61 s par étape et 2,2 Go de VRAM quel que soit le rang ; seule la taille de
  l'adaptateur augmente. Le coût vient du nombre d'étapes.
- **Fuite de style** : aucune (`style_sim` hors domaine ≤ 0,02).

### LoRA retenue (phase 5)

La règle fixée avant les résultats désigne **rang 32, 2000 étapes** (gain de style +0,106, garde-fous
respectés ; voir `results/figures/phase5_pareto.png`). Ses signes de surapprentissage (validation
+1,85 %, diversité en baisse, respect du texte hors domaine −1,6) ne sont pas couverts par les
garde-fous : c'est une limite de la règle, discutée dans le rapport. Le balayage d'intensité vérifie
si une intensité réduite les corrige. Alternative économique sur le front de Pareto : **rang 8,
1000 étapes** (10 min d'entraînement, 6 Mo, aucune dégradation hors domaine).

### Intensité de la LoRA retenue (phase 5)

| Intensité | Gain de style* | `clip_t` domaine | `clip_t` hors domaine | Style en transfert |
|---|---|---|---|---|
| 0 (baseline) | – | 28,4 | 26,2 | 0,22 |
| 0,25 | +0,041 | 29,2 | 26,2 | 0,22 |
| **0,5** | **+0,065** | **29,1** | **26,0** | 0,22 |
| 0,75 | +0,091 | 26,6 | 25,2 † | 0,22 |
| 1,0 | +0,106 | 27,8 | 24,6 † | 0,30 |
| 1,25 | +0,094 | 27,1 | 24,5 † | 0,41 |
| 1,5 | +0,075 | 26,1 | 25,3 | 0,51 |

\* toutes les intensités améliorent le style au-delà du bruit. † baisse de `clip_t` hors domaine au-delà
du bruit (intervalle à 95 %). Figures : `results/figures/intensity_courbes.png`, `intensity_planche.jpg`.

**Intensité recommandée : 0,5**, la plus forte sans dégradation mesurable du respect du texte (61 % du
gain de style maximal) : elle corrige la dérive hors domaine observée à 1,0. Le style ne passe aux
objets nouveaux qu'à partir de 1,0, et l'écrase au-delà de 1,25. L'intensité ne change pas le coût
(4,5 s par image et 3,2 Go à toutes les intensités). C'est la valeur par défaut de la démo.

## Livrables

| Livrable | Emplacement |
|---|---|
| Rapport final | [report/rapport.md](report/rapport.md) |
| Fiche du modèle | [docs/fiche_modele.md](docs/fiche_modele.md) |
| Réflexion éthique | [docs/reflexion_ethique.md](docs/reflexion_ethique.md) |
| Licences des images | [docs/licences.csv](docs/licences.csv) |
| Fiche des données | [data/DATASET_CARD.md](data/DATASET_CARD.md) |
| Démo et vidéo | [demo/](demo/) |

## Conventions de travail

- Pas de fichiers lourds dans Git (voir `.gitignore`).
- Commits fréquents, préfixés par la nature du travail :
  `data:`, `train:`, `eval:`, `demo:`, `docs:`, `chore:`.
- Les tâches sont réparties par issues, et chaque membre contribue de façon visible.
- Chaque expérience est décrite par un fichier de `configs/` et relançable à partir de lui.
