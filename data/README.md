# Données

Ce dossier ne contient **aucune donnée lourde**. Les images sont récupérées par script
et ignorées par Git.

- `raw/` : images téléchargées (non versionnées)
- `processed/` : images 512 × 512 filtrées, légendées, séparées en train/test (non versionnées)

Versionnés : `selection.txt` (images retenues), `captions.csv` (légendes) et
`DATASET_CARD.md` (fiche des données). Les licences de chaque image sont dans
`docs/licences.csv`. Les scripts sont dans `src/lora_zellige/`.
