# Configurations des expériences

Un fichier YAML par expérience, nommé `<phase>_<description>.yaml`
(exemple : `train_r8_s500.yaml`).

| Fichier | Rôle |
|---|---|
| `data.yaml` | collecte et préparation des données |
| `prompts.yaml` | prompts et seeds d'évaluation, communs à toutes les expériences |
| `baseline.yaml` | paramètres de génération et d'évaluation (baseline et LoRA) |
| `train_r8_s500.yaml` | première LoRA : rang 8, 500 étapes |
| `train_r{4,8,16,32}_s2000.yaml` | entraînements de la grille (phase 4) |
| `grid_phase4.yaml` | liste des entraînements et des étapes évaluées |

Chaque entraînement est relancé uniquement à partir de son fichier de configuration,
ce qui garantit la reproductibilité.

Paramètres attendus : modèle de base, rang, alpha, nombre d'étapes, learning rate,
taille de batch, résolution, seed, chemins des données.

Plan des expériences (phase 4) :

| Étape | Variable | Valeurs | Valeurs fixes |
|---|---|---|---|
| A | Rang | 4, 8, 16, 32 | 500 étapes, puis 2000 étapes |
| B | Étapes | 250, 500, 1000, 2000 | rang 8 |

Le plan initial comparait les rangs à 500 étapes seulement. La phase 3 n'y montrant pas d'effet
net, la comparaison est répétée à 2000 étapes.
