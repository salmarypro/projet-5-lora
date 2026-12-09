# Fiche des données : zellige marocain

## Résumé

| Élément | Valeur |
|---|---|
| Domaine | Zellige marocain (mosaïques géométriques d'émail), un seul style |
| Source | Wikimedia Commons (API publique) |
| Images candidates collectées | 90 |
| Images retenues après tri | 38 |
| Entraînement | 30 images |
| Test (généralisation, jamais vues à l'entraînement) | 8 images |
| Format | PNG 512 × 512, recadrage centré |
| Légendes | Une phrase courte par image, en anglais, préfixée par le jeton `zlg_style, zellige mosaic,` |

## Licences

Toutes les images sont sous licence CC0 ou Creative Commons avec réutilisation autorisée
(CC BY 2.0/3.0/4.0, CC BY-SA 2.0/3.0/4.0). Les licences NC et ND ont été exclues.
Auteur, licence et URL de chaque image sont dans [`../docs/licences.csv`](../docs/licences.csv).

Obligations à respecter :
- **Attribution** (CC BY et CC BY-SA) : citer les auteurs de `docs/licences.csv` dans le rapport
  et la démo.
- **Partage dans les mêmes conditions** (CC BY-SA, majoritaire) : à prendre en compte pour la
  diffusion des poids LoRA. Voir `docs/fiche_modele.md`.

## Procédure de constitution

1. `lora_zellige.data_collect` : recherche par mots-clés sur Commons, filtre automatique
   (taille minimale 900 px, JPEG/PNG, licence autorisée).
2. Tri visuel manuel (`data/selection.txt`). Écartés : portraits, personnes identifiables,
   poteries et objets, plats, schémas, vitrines de musée, vues de bâtiments entiers
   (le Maroc n'a pas de liberté de panorama).
3. `lora_zellige.data_prepare` : recadrage centré 512 × 512, déduplication par hash perceptuel
   (distance de Hamming ≤ 8), découpage train/test avec graine fixe (42).
4. Légendes écrites à la main d'après chaque image, puis relues.

## Limites connues

- Jeu très petit (30 images d'entraînement) : risque de surapprentissage, qui est justement
  étudié dans les expériences.
- Le recadrage carré centré coupe une partie des images rectangulaires.
- Quelques images sont moins pures (fontaines, arches, bandeaux de calligraphie en plâtre
  autour des tuiles), ce qui reflète l'usage réel du zellige mais élargit un peu le style.
- Plusieurs images viennent des mêmes auteurs et lieux (4 images d'un même auteur,
  6 d'un autre) : diversité limitée.

## Reconstitution

```bash
python -m lora_zellige.data_collect --config configs/data.yaml
python -m lora_zellige.data_prepare --config configs/data.yaml
```

La collecte interroge Commons en direct : les résultats de recherche peuvent évoluer.
`data/selection.txt` et `docs/licences.csv` fixent la sélection utilisée dans ce projet.
