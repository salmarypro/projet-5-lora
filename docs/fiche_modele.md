# Fiche du modèle : LoRA zellige pour Stable Diffusion 1.5

## Résumé

| Élément | Valeur |
|---|---|
| Type | Adaptateur LoRA (Low-Rank Adaptation) pour un modèle texte-image |
| Modèle de base | Stable Diffusion 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`) |
| Domaine | Zellige marocain : mosaïques de pièces d'émail taillées, rosaces étoilées |
| Jeton de style | `zlg_style, zellige mosaic,` en tête du prompt |
| Parties adaptées | Projections d'attention de l'UNet (`to_q`, `to_k`, `to_v`, `to_out.0`) ; encodeur de texte et VAE gelés |
| Version retenue | rang 32, 2000 étapes (6,4 millions de paramètres, 24,4 Mo) ; alternative légère : rang 8, 1000 étapes (1,6 million, 6,1 Mo) ; intensité recommandée : **0,5** |
| Format | `pytorch_lora_weights.safetensors` (format diffusers), hors du dépôt Git |
| Auteure | salma (compte GitHub `salmarypro`) |

## Usage prévu

- Projet pédagogique : montrer comment spécialiser un grand modèle texte-image sur un style
  précis avec peu de données et peu de calcul.
- Exploration visuelle et inspiration (motifs, palettes, compositions de zellige), avec une
  comparaison explicite au modèle de base.

## Usages hors périmètre

- Présenter les images comme des photographies réelles, des œuvres d'artisans ou des
  documents historiques.
- Produire des objets commerciaux présentés comme de l'artisanat marocain authentique.
- Générer de la calligraphie, en particulier religieuse : le modèle produit des pseudo-écritures
  sans sens, ce qui peut être perçu comme irrespectueux (voir la réflexion éthique).
- Tout usage interdit par la licence CreativeML OpenRAIL-M du modèle de base.

## Données d'entraînement

- 30 photographies d'entraînement et 8 de test (jamais vues pendant l'entraînement), issues de
  Wikimedia Commons, recadrées en 512 × 512, avec une légende courte écrite à la main pour chacune.
- Licences des 38 images : CC BY-SA (26), CC BY (11), CC0 (1). Les licences NC et ND sont exclues.
  Les 26 auteurs sont crédités dans [licences.csv](licences.csv).
- Fiche complète : [data/DATASET_CARD.md](../data/DATASET_CARD.md).

## Entraînement

| Paramètre | Valeur |
|---|---|
| Rang / alpha | alpha égal au rang (échelle constante entre les rangs comparés) |
| Optimisation | AdamW, LR 1e-4 constante après 25 étapes d'échauffement, batch 2 |
| Perte | MSE pondérée Min-SNR (γ = 5) |
| Augmentation | miroir horizontal |
| Précision | UNet en fp16, paramètres LoRA en fp32, gradient checkpointing |
| Matériel | Google Colab, GPU Tesla T4 (16 Go) |

Mesure de la phase 3 (rang 8, 500 étapes) : 1,59 million de paramètres entraînés (0,19 % de
l'UNet), adaptateur de 6,1 Mo, 5 min 20 d'entraînement (0,64 s par étape), 2,2 Go de VRAM.

## Évaluation

Protocole identique pour toutes les versions : 22 prompts × 3 graines (dans le domaine,
transfert vers des objets nouveaux, hors domaine sans jeton, légendes des 8 images de test).

| Critère | Mesure |
|---|---|
| Respect du texte | score CLIP texte-image (`clip_t`), prompt sans le jeton |
| Style | similarité DINOv2 au centroïde des images d'entraînement (`style_sim`) |
| Généralisation | similarité DINOv2 à l'image de test décrite par le prompt (`ref_sim`) |
| Copie | similarité DINOv2 maximale à une image d'entraînement (`max_train_sim`) |
| Diversité | similarité DINOv2 entre graines d'un même prompt (`seed_sim`) |

Résultats de la version retenue (rang 32, 2000 étapes), écarts à la baseline :
gain de style moyen +0,106 ; `style_sim` +0,10 dans le domaine et +0,14 sur les légendes de test,
`ref_sim` +0,08 (au-delà de l'incertitude) ; `clip_t` −0,6 dans le domaine mais −1,6 hors domaine ;
`max_train_sim` +0,11 ; `seed_sim` +0,31 ; perte de validation +1,85 %. Style nettement acquis, au
prix d'un surapprentissage visible (compositions moins variées, léger effet sur les prompts sans jeton).

**Intensité.** À 0,5, la LoRA conserve 61 % du gain de style (+0,065) sans aucune dégradation mesurable
du respect du texte (`clip_t` +0,6 dans le domaine, −0,3 hors domaine, dans l'incertitude). La
dégradation hors domaine apparaît à partir de 0,75 ; au-delà de 1,25, le style écrase le sujet.
Utiliser 0,5 par défaut, 1,0 pour appliquer le style à des objets nouveaux.
Résultats de la première LoRA (rang 8, 500 étapes) : gain de style modeste (+0,06 dans le
domaine), dans les marges d'incertitude ; pas de fuite hors domaine ; diversité en baisse
(`seed_sim` 0,48 → 0,62 dans le domaine). Détails : [README](../README.md#résultats-principaux).

## Limites connues

- Très petit jeu de données (30 images) : diversité limitée, plusieurs images d'un même auteur
  et de quelques sites (surtout des monuments restaurés et visités).
- Surapprentissage : au-delà d'environ 500 étapes, la perte de validation remonte et la diversité
  entre graines baisse ; la version rang 32 dégrade légèrement les prompts hors domaine.
- Le style appris reste partiel : géométrie des rosaces souvent approximative, motifs parfois
  proches du carreau peint plutôt que de la mosaïque taillée.
- Les métriques automatiques (CLIP, DINOv2) sont des approximations : elles ne remplacent pas
  l'avis d'un artisan ou d'un spécialiste du zellige.
- Hérite des biais et limites de Stable Diffusion 1.5.

## Licence et diffusion

- Le modèle de base impose la licence **CreativeML OpenRAIL-M** et ses restrictions d'usage,
  qui s'appliquent aussi à cet adaptateur.
- La majorité des images d'entraînement sont sous **CC BY-SA** (partage dans les mêmes
  conditions). Le statut juridique des poids d'un modèle entraîné sur des œuvres sous licence
  n'est pas tranché. Par prudence, en cas de diffusion des poids : créditer les auteurs de
  `licences.csv`, indiquer les licences d'origine, et diffuser sous des conditions compatibles
  avec CC BY-SA et OpenRAIL-M.
- Les poids ne sont pas publiés dans le dépôt Git.

## Impact environnemental

Calcul sur un GPU T4 de Google Colab : environ 5 minutes pour la première LoRA, environ 3 heures
pour l'ensemble de la grille d'expériences (phase 4), quelques minutes par évaluation complète.
L'entraînement d'une LoRA représente une fraction infime du coût d'entraînement du modèle de base.
