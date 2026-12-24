# Adapter un modèle texte-image au zellige marocain avec LoRA

**Projet 5 : rapport final**
Auteure : salma · Dépôt : https://github.com/salmarypro/projet-5-lora

---

## Résumé

Ce projet spécialise Stable Diffusion 1.5 sur un style précis, le zellige marocain, sans
réentraîner le modèle : une adaptation LoRA de quelques millions de paramètres est apprise sur
30 photographies libres de droits. Un protocole d'évaluation unique (22 prompts × 3 graines,
cinq métriques automatiques) compare le modèle de base et chaque adaptation selon les trois
critères du cahier des charges : respect du texte, coût, surapprentissage. Une grille fait varier
le rang (4 à 32) et le nombre d'étapes (250 à 2000). La LoRA retenue (rang 32, 2000 étapes, 20 minutes
d'entraînement sur un GPU T4, 24 Mo) transmet nettement le style, avec des gains au-delà de
l'incertitude, mais surapprend : diversité réduite et respect du texte dégradé hors domaine à pleine
intensité. Utilisée à l'intensité 0,5, elle conserve 61 % du gain de style sans aucune dégradation
mesurable du respect du texte. Une application de démonstration permet d'écrire un prompt, de régler
l'intensité de la LoRA et de comparer avant / après.

---

## 1. Introduction

Les modèles texte-image généralistes connaissent mal les styles rares. Interrogé sur le zellige,
Stable Diffusion 1.5 produit des carreaux peints génériques plutôt que des mosaïques de pièces
taillées. Réentraîner le modèle (environ 860 millions de paramètres pour l'UNet) est hors de
portée d'un projet sans GPU. LoRA (*Low-Rank Adaptation*) ajoute à certaines couches une petite
correction de rang faible, seule à être entraînée : le modèle d'origine reste intact, et
l'adaptation pèse quelques mégaoctets.

**Questions étudiées.**
1. Une LoRA apprise sur 30 images transmet-elle le style zellige ?
2. Quel est l'effet du rang (taille de l'adaptation) et du nombre d'étapes ?
3. À quel prix : respect du texte, temps, mémoire, surapprentissage ?

---

## 2. Données

| Élément | Valeur |
|---|---|
| Source | Wikimedia Commons, collecte par l'API publique |
| Candidats | 90 images (licence libre, au moins 900 px) |
| Retenues | 38 après tri visuel : 30 pour l'entraînement, 8 pour le test |
| Licences | CC BY-SA (26), CC BY (11), CC0 (1) ; NC et ND exclues |
| Préparation | recadrage centré 512 × 512, déduplication par hash perceptuel, découpage avec graine fixe |
| Légendes | une phrase descriptive par image, préfixée du jeton `zlg_style, zellige mosaic,` |

**Tri.** Ont été écartés les portraits et personnes identifiables, les poteries et objets, les
schémas, les vitrines de musée et les vues de bâtiments entiers (le Maroc n'a pas de liberté de
panorama). La sélection (`data/selection.txt`) et les licences (`docs/licences.csv`) sont
versionnées : `data_collect --from-selection` retélécharge exactement les mêmes images.

**Limites.** Peu d'images, plusieurs d'un même auteur ou d'un même site, quelques bandeaux de
calligraphie et de plâtre sculpté autour des tuiles. Fiche complète :
[data/DATASET_CARD.md](../data/DATASET_CARD.md).

---

## 3. Méthode

### 3.1 Adaptation LoRA

Des adaptateurs LoRA sont ajoutés aux projections d'attention de l'UNet (`to_q`, `to_k`, `to_v`,
`to_out.0`). L'encodeur de texte et le VAE restent gelés. Pour une matrice de poids W, la LoRA
apprend W + (α/r)·B·A, avec A et B de rang r. L'alpha est fixé égal au rang : le facteur d'échelle
reste 1 et seule la capacité de l'adaptation varie d'un rang à l'autre.

### 3.2 Entraînement

| Paramètre | Valeur | Raison |
|---|---|---|
| Optimiseur | AdamW, LR 1e-4 constante, 25 étapes d'échauffement | une sauvegarde à N étapes équivaut à un run de N étapes |
| Batch | 2 (60 images avec les miroirs) | tient sur un T4 |
| Perte | MSE pondérée Min-SNR (γ = 5) | convergence plus stable |
| Mémoire | latents et embeddings pré-calculés, UNet fp16 + LoRA fp32, gradient checkpointing | 2,2 Go de VRAM mesurés |
| Validation | MSE sur les 8 images de test, bruit et pas de temps fixes | courbe comparable entre runs |

Toute expérience se relance depuis son fichier de `configs/`.

### 3.3 Protocole d'évaluation

Le même protocole sert à la baseline et à chaque LoRA : 25 pas DPM-Solver++, guidance 7,5,
512 × 512, 3 graines fixes.

| Catégorie | Prompts | Rôle |
|---|---|---|
| Dans le domaine | 5 | scènes de zellige absentes de l'entraînement |
| Transfert | 5 | style appliqué à des objets nouveaux (théière, piscine, vélo…) |
| Hors domaine | 4 | sans jeton : vérifie que le modèle n'est pas dégradé |
| Légendes de test | 8 | comparées aux vraies images de test |

| Métrique | Mesure | Critère du cahier des charges |
|---|---|---|
| `clip_t` | score CLIP texte-image, prompt sans le jeton | respect du texte |
| `style_sim` | similarité DINOv2 au centroïde des images d'entraînement | style |
| `ref_sim` | similarité DINOv2 à l'image de test décrite | généralisation |
| `max_train_sim` | similarité DINOv2 maximale à une image d'entraînement | surapprentissage (copie) |
| `seed_sim` | similarité DINOv2 entre graines d'un même prompt | surapprentissage (diversité) |
| temps, VRAM, taille | mesurés à l'entraînement et à la génération | coût |

Les écarts à la baseline sont calculés à prompt et graine identiques, avec un intervalle de
confiance à 95 % par bootstrap sur les prompts. Avec 4 à 8 prompts par catégorie, ces intervalles
restent larges : un écart n'est jugé net que s'il les dépasse.

**Choix de la LoRA retenue.** Une règle est fixée avant d'avoir les résultats : maximiser le gain
de style moyen, à condition de respecter trois garde-fous (baisse de `clip_t` limitée à 1,5 point,
fuite de style hors domaine inférieure à 0,05, hausse de `max_train_sim` inférieure à 0,15) ; à
gain quasi égal, la LoRA la moins coûteuse l'emporte.

---

## 4. Résultats

### 4.1 Baseline

| Catégorie | `clip_t` | `style_sim` |
|---|---|---|
| Dans le domaine | 28,4 | 0,52 |
| Transfert | 28,2 | 0,22 |
| Hors domaine | 26,2 | 0,01 |
| Légendes de test | 28,7 | 0,50 (`ref_sim` 0,50) |

Coût de génération : 4,1 s par image et 3,2 Go de VRAM sur un T4 (4,5 s par image avec la LoRA
de la phase 3). Le modèle de base produit
des carreaux peints (type azulejo, grilles carrées, bleu et blanc dominant), peu de rosaces
étoilées, et des fontaines d'aspect européen. Les prompts hors domaine sont de bonne qualité.

### 4.2 Première LoRA : rang 8, 500 étapes

| Mesure | Baseline | LoRA | Écart [IC 95 %] |
|---|---|---|---|
| `style_sim`, dans le domaine | 0,52 | 0,58 | +0,06 [−0,02 ; +0,14] |
| `style_sim`, légendes de test | 0,50 | 0,57 | +0,07 [−0,01 ; +0,15] |
| `ref_sim`, légendes de test | 0,50 | 0,52 | +0,02 [−0,05 ; +0,07] |
| `clip_t`, dans le domaine | 28,4 | 27,2 | −1,2 [−3,6 ; +1,6] |
| `style_sim`, hors domaine | 0,01 | 0,01 | 0,00 [0,00 ; +0,01] |
| `seed_sim`, dans le domaine | 0,48 | 0,62 | +0,14 |

Coût : 1,59 million de paramètres entraînés (0,19 % de l'UNet), 5 min 20 d'entraînement
(0,64 s par étape), 2,2 Go de VRAM, adaptateur de 6,1 Mo.

Le style progresse visiblement (pièces taillées, niches carrelées), sans fuite hors domaine ni
copie des images d'entraînement, mais aucun écart ne dépasse nettement l'incertitude. La perte
de validation bouge à peine (0,1206 → 0,1205, minimum à l'étape 175). La baisse de diversité
entre graines est le premier signe à surveiller. D'où la grille de la phase 4, avec des
entraînements jusqu'à 2000 étapes.

### 4.3 Grille : rang et nombre d'étapes

Chaque rang est entraîné une fois jusqu'à 2000 étapes ; grâce au taux d'apprentissage constant,
ses sauvegardes intermédiaires valent des runs plus courts. Le rang 8 est évalué à 250, 500, 1000
et 2000 étapes, les rangs 4, 16 et 32 à 500 et 2000 étapes, soit 10 LoRA.

| LoRA | Gain de style* | `clip_t` domaine | `clip_t` hors domaine | `max_train_sim` | `seed_sim` | Validation | Taille |
|---|---|---|---|---|---|---|---|
| baseline | – | 28,4 | 26,2 | 0,60 | 0,48 | – | – |
| r8 / 250 | +0,042 | 28,2 | 26,9 | 0,62 | 0,55 | −0,05 % | 6,1 Mo |
| r8 / 500 | +0,051 | 27,2 | 27,0 | 0,67 | 0,62 | +0,18 % | 6,1 Mo |
| r8 / 1000 | +0,069 | 27,8 | 26,9 | 0,68 | 0,66 | +0,52 % | 6,1 Mo |
| r8 / 2000 | +0,068 | 27,2 | 26,2 | 0,66 | 0,70 | +1,14 % | 6,1 Mo |
| r4 / 500 | +0,048 | 26,8 | 26,1 | 0,66 | 0,60 | +0,12 % | 3,1 Mo |
| r4 / 2000 | +0,058 | 27,1 | 25,1 | 0,66 | 0,72 | +1,14 % | 3,1 Mo |
| r16 / 500 | +0,060 | 26,4 | 26,7 | 0,67 | 0,61 | +0,16 % | 12,2 Mo |
| r16 / 2000 | +0,081 | 27,5 | 26,6 | 0,71 | 0,80 | +1,36 % | 12,2 Mo |
| r32 / 500 | +0,031 | 26,7 | 26,9 | 0,63 | 0,65 | +0,22 % | 24,4 Mo |
| r32 / 2000 | +0,106 | 27,8 | 24,6 | 0,71 | 0,79 | +1,85 % | 24,4 Mo |

\* moyenne des écarts à la baseline de `style_sim` (dans le domaine et sur les légendes de test) et
de `ref_sim`. « Validation » : variation de la perte de validation depuis le début de l'entraînement.

![Effet du rang et du nombre d'étapes](../results/figures/phase4_courbes.png)

![Pertes de validation](../results/figures/phase4_validation.png)

**Nombre d'étapes.** Les métriques de style progressent jusqu'à 1000-2000 étapes. Mais la perte de
validation est minimale très tôt (étape 150 pour les rangs 4, 16 et 32, étape 550 pour le rang 8),
puis remonte régulièrement. La diversité entre graines baisse en parallèle (`seed_sim` de 0,48 à
0,70-0,80) : le modèle se rapproche des images d'entraînement et produit des compositions
répétitives. C'est le surapprentissage attendu avec 30 images.

**Rang.** À 500 étapes, le rang n'a pas d'effet net sur le style. À 2000 étapes, les rangs 16 et 32
apportent le plus de style, avec des écarts à la baseline qui dépassent l'incertitude dans le
domaine, sur les légendes de test et en transfert. Ce sont aussi ceux qui se rapprochent le plus des
images d'entraînement (`max_train_sim` +0,11) et dont la validation remonte le plus. Le rang 32 est
le seul à dégrader nettement le respect du texte hors domaine : −1,6 point, IC 95 % [−3,5 ; −0,5].
Sur les planches, le phare du prompt « a lighthouse on a cliff at sunset » y devient presque
invisible.

**Coût.** Le temps par étape (0,61 s) et la VRAM d'entraînement (2,17 à 2,24 Go) sont quasi
identiques pour tous les rangs ; seuls le nombre de paramètres (0,8 à 6,4 millions, soit 0,09 % à
0,74 % de l'UNet) et la taille de l'adaptateur (3,1 à 24,4 Mo) doublent à chaque rang. Le coût
d'entraînement dépend donc du nombre d'étapes : 2,5 minutes pour 250 étapes, 20 minutes pour 2000.

**Fuite de style.** Aucune : sans le jeton, `style_sim` hors domaine reste inférieur ou égal à 0,02
pour toutes les LoRA.

**Observation visuelle.** L'effet est plus marqué que ne le suggèrent les métriques. Dès 1000 étapes,
les fontaines deviennent des niches à arc entièrement carrelées, les murs de riad apparaissent et
les rosaces sont faites de pièces taillées. À 2000 étapes en rang 8, le style prend le pas sur le
sujet : le vélo du prompt de transfert devient un objet entièrement couvert de mosaïque.

### 4.4 Choix de la LoRA, compromis et intensité

![Coût, gain de style et respect du texte](../results/figures/phase5_pareto.png)

**LoRA retenue : rang 32, 2000 étapes.** C'est le plus fort gain de style (+0,106) parmi les sept LoRA
qui respectent les trois garde-fous ; trois LoRA à 500 étapes (rangs 4, 16 et 32) sont exclues car
elles perdent plus de 1,5 point de `clip_t` dans le domaine. Détail :
`results/tables/phase5_selection.json`.

**Limite de la règle.** La LoRA retenue présente aussi les signes de surapprentissage les plus forts :
perte de validation en hausse de 1,85 %, diversité en baisse (`seed_sim` +0,31) et respect du texte
hors domaine en recul de 1,6 point. Les garde-fous ne mesuraient ni la diversité, ni `clip_t` hors
domaine. Nous conservons le choix issu de la règle, fixée avant les résultats, plutôt que de la
modifier après coup, et signalons cette lacune.

**Alternative économique.** Sur le front de Pareto, **rang 8, 1000 étapes** offre 65 % du gain de style
pour moitié moins d'entraînement (10 minutes), un adaptateur 4 fois plus léger (6,1 Mo), aucune
dégradation hors domaine (`clip_t` +0,7) et une perte de diversité plus modérée.

**Intensité.** La LoRA retenue est évaluée aux intensités 0,25 à 1,5 avec le protocole complet.
À l'intensité 1,0, les métriques retrouvent exactement celles de la grille : la génération est
reproductible.

| Intensité | Gain de style* | `clip_t` domaine | `clip_t` hors domaine | Style en transfert |
|---|---|---|---|---|
| 0 (baseline) | – | 28,4 | 26,2 | 0,22 |
| 0,25 | +0,041 | 29,2 | 26,2 | 0,22 |
| **0,5** | **+0,065** | **29,1** | **26,0** | 0,22 |
| 0,75 | +0,091 | 26,6 | 25,2 † | 0,22 |
| 1,0 | +0,106 | 27,8 | 24,6 † | 0,30 |
| 1,25 | +0,094 | 27,1 | 24,5 † | 0,41 |
| 1,5 | +0,075 | 26,1 | 25,3 | 0,51 |

\* gain significatif à toutes les intensités. † baisse de `clip_t` hors domaine au-delà de
l'incertitude.

![Effet de l'intensité](../results/figures/intensity_courbes.png)

![Même prompt, même graine, intensité croissante](../results/figures/intensity_planche.jpg)

- Le style progresse dès 0,25 et culmine dans le domaine à 1,0.
- Le respect du texte reste intact jusqu'à 0,5 ; hors domaine, il baisse nettement à partir de 0,75.
  Sur la planche, le décor du chat change à partir de 0,75.
- Le style ne s'applique aux objets nouveaux qu'à partir de 1,0 ; au-delà de 1,25, il écrase le sujet
  (théière et piscine noyées dans la mosaïque) et les métriques de style dans le domaine redescendent.
- L'intensité ne change pas le coût : 4,5 s par image et 3,2 Go de VRAM à toutes les intensités.

**Intensité recommandée : 0,5.** C'est la plus forte intensité sans dégradation mesurable du respect du
texte ; elle conserve 61 % du gain de style maximal et corrige la dérive hors domaine de la LoRA
retenue. Ce réglage, choisi après lecture des courbes, repose sur un critère explicite (aucun écart
de `clip_t` au-delà de l'incertitude). L'intensité est ainsi un levier simple, sans coût, contre le
surapprentissage.

---

## 5. Démonstration

Application Gradio (`demo/app.py`, lancée sur Colab par `notebooks/05_demo.ipynb`) :
1. écrire un prompt (le jeton de style est ajouté automatiquement, désactivable) ;
2. régler l'intensité de la LoRA de 0 à 1,5 ;
3. comparer le modèle de base et le modèle adapté avec la même graine ;
4. balayer l'intensité sur une même image.

L'intensité par défaut est 0,5, la valeur recommandée par la phase 5. Vidéo : `demo/demo_zellige.mp4`.

---

## 6. Discussion

**Ce qui fonctionne.** Le pipeline est entièrement reproductible : données retéléchargées à
l'identique, un fichier de configuration par expérience, graines fixes, tests automatiques et
tests de fumée sur CPU. Les choix de conception réduisent le calcul : un seul entraînement par
rang, latents pré-calculés, adaptateurs de quelques mégaoctets.

**Limites.**
- La règle de choix ne protégeait ni la diversité ni le respect du texte hors domaine : la LoRA
  retenue est celle qui surapprend le plus. Une règle future devrait inclure ces deux garde-fous.
- La perte de validation (débruitage) remonte bien avant que les métriques de style ne plafonnent :
  elle signale le surapprentissage, mais ne suffit pas à choisir le meilleur point d'arrêt.
- 30 images : la diversité du style appris est bornée par celle du jeu de données.
- Les métriques automatiques sont des indicateurs : DINOv2 mesure une proximité visuelle
  générale, pas la justesse géométrique d'une rosace. Aucun jugement humain systématique n'a
  été réalisé.
- Peu de prompts par catégorie, donc des intervalles de confiance larges.
- Une seule graine d'entraînement par configuration : la variabilité entre entraînements n'est
  pas mesurée.

**Pistes.** Faire évaluer les images par des artisans ou des spécialistes ; agrandir et diversifier
le jeu de données ; adapter aussi l'encodeur de texte ; comparer des variantes (DoRA, rsLoRA) ;
tester SDXL.

---

## 7. Éthique

Droits sur les images, patrimoine culturel et artisans, attribution culturelle, calligraphie
religieuse, transparence et coût environnemental sont traités dans
[docs/reflexion_ethique.md](../docs/reflexion_ethique.md). Usages prévus, limites et licence de
l'adaptateur : [docs/fiche_modele.md](../docs/fiche_modele.md).

---

## 8. Conclusion

1. **Une LoRA apprise sur 30 images transmet-elle le style ?** Oui. Les meilleures adaptations
   améliorent toutes les métriques de style au-delà de l'incertitude (jusqu'à +0,10 de similarité au
   style dans le domaine et +0,14 sur les légendes de test), et l'effet visuel est net : pièces
   taillées, rosaces étoilées, niches et murs entièrement carrelés.
2. **Effet du rang et des étapes ?** Le nombre d'étapes compte plus que le rang. À 500 étapes, le rang
   ne change rien de mesurable ; à 2000 étapes, les grands rangs apportent plus de style, mais aussi
   plus de proximité aux images d'entraînement. La perte de validation remonte dès 150 à 550 étapes :
   avec 30 images, le surapprentissage arrive vite.
3. **À quel prix ?** Faible en calcul : 0,61 s par étape et 2,2 Go de VRAM quel que soit le rang, de 2,5
   à 20 minutes d'entraînement, des adaptateurs de 3 à 24 Mo, et 10 % de temps de génération en plus.
   Le vrai coût est le surapprentissage : diversité réduite et dégradation des prompts hors domaine à
   pleine intensité.

**Recommandation.** La LoRA rang 32, 2000 étapes, utilisée à l'intensité 0,5 : 61 % du gain de style
maximal, sans dégradation mesurable du respect du texte. Pour un budget minimal, la LoRA rang 8,
1000 étapes (10 minutes, 6 Mo) offre un bon compromis sans dégrader les prompts hors domaine.
Prochaines étapes : faire juger les images par des artisans, élargir le jeu de données et intégrer
la diversité et le respect du texte hors domaine dans la règle de choix.

---

## Annexe : reproduire les expériences

```bash
pip install -r requirements.txt && pip install -e .
python -m lora_zellige.data_collect --from-selection data/selection.txt
python -m lora_zellige.data_prepare
python -m lora_zellige.generate --config configs/baseline.yaml          # baseline
python -m lora_zellige.train    --config configs/train_r8_s500.yaml     # première LoRA
python -m lora_zellige.grid     --config configs/grid_phase4.yaml       # grille (environ 3 h, T4)
python -m lora_zellige.analysis --summary results/tables/phase4_summary.csv --name phase5
python -m lora_zellige.intensity                                        # balayage d'intensité
python demo/app.py --lora <dossier des poids retenus>                   # démo
```

Notebooks Colab, dans l'ordre : `01_donnees`, `02_baseline`, `03_modele_lora`, `03b_grille`,
`04_evaluation`, `05_demo`.

## Références

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022.
- Hang et al., *Efficient Diffusion Training via Min-SNR Weighting Strategy*, ICCV 2023.
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021.
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024.
- Bibliothèques : diffusers, PEFT, transformers, accelerate (Hugging Face) ; Gradio.
- Images : Wikimedia Commons, auteurs crédités dans `docs/licences.csv`.
