# Projet 5 — Adapter un modèle texte-image avec LoRA

> **En une phrase :** spécialiser un modèle texte-image existant sur un domaine précis (par exemple l'architecture marocaine ou les ornements), sans réentraîner tout le modèle.

---

## Sommaire

1. [Mission](#1-mission)
2. [Jeu de données](#2-jeu-de-données)
3. [Notions techniques](#3-notions-techniques)
4. [Démo finale](#4-démo-finale)
5. [Organisation du dépôt](#5-organisation-du-dépôt)
6. [Règles de travail avec Git](#6-règles-de-travail-avec-git)
7. [Checklist](#7-checklist)

---

## 1. Mission

- [ ] Rassembler **20 à 50 images** autorisées et bien légendées.
- [ ] Tester une **première LoRA simple**.
- [ ] Comparer **plusieurs rangs LoRA** et **plusieurs nombres d'étapes**.
- [ ] Évaluer :
  - le **respect du texte** (fidélité au prompt) ;
  - le **coût** (temps, mémoire, ressources) ;
  - le **surapprentissage**.

---

## 2. Jeu de données

### 2.1 Recommandations

| Élément | Recommandation |
|---|---|
| **Jeu principal** | Mini-jeu local de 20 à 50 images autorisées d'un domaine précis : architecture marocaine, zellige, portes, calligraphie non sensible ou ornements. |
| **Sources possibles** | Wikimedia Commons, Openverse ou photographies réalisées par l'équipe. |
| **Licences** | Chaque image doit avoir une licence compatible. |
| **Légendes** | Une légende courte et descriptive par image. |

### 2.2 Préparation

1. Redimensionner toutes les images en **512 × 512**.
2. Supprimer les **doublons**, les **filigranes** et les **images trop semblables**.
3. Réserver **5 à 10 images** pour tester la **généralisation** (jeu de test).

### 2.3 À éviter

- ❌ Mélanger plusieurs styles ou concepts.
- ❌ Utiliser le nom d'un artiste vivant.
- ❌ Utiliser des images sans autorisation.

---

## 3. Notions techniques

| Notion | Définition |
|---|---|
| **LoRA** | Petite adaptation ajoutée à un grand modèle. |
| **Rang** | Taille de cette adaptation. |
| **Prompt** | Texte qui décrit l'image à produire. |

---

## 4. Démo finale

Une application simple permettant de :

1. **Écrire un prompt** ;
2. **Régler l'intensité** de la LoRA ;
3. **Comparer avant / après** (modèle de base vs modèle adapté).

---

## 5. Organisation du dépôt

Le dépôt est le **carnet de bord du projet**. Il doit montrer :
- **ce que** vous avez fait ;
- **qui** l'a fait ;
- **comment** relancer les expériences.

### 5.1 Arborescence

```
projet-5-lora/
├── README.md        # Présentation, installation, commande de lancement, résultats principaux
├── notebooks/       # Notebooks numérotés : données, baseline, modèle, évaluation, démo
├── src/             # Code réutilisable du projet
├── configs/         # Paramètres des expériences
├── data/            # Script de téléchargement et fiche des données (sans données lourdes)
├── results/         # Figures, tableaux et exemples générés
├── demo/            # Application simple et courte vidéo
├── report/          # Rapport final
└── docs/            # Licences, fiche du modèle et réflexion éthique
```

### 5.2 Détail des dossiers

| Dossier | Contenu |
|---|---|
| `README.md` | Présentation, installation, commande de lancement et résultats principaux. |
| `notebooks/` | Notebooks numérotés : données, baseline, modèle, évaluation, démo. |
| `src/` | Code réutilisable du projet. |
| `configs/` | Paramètres des expériences. |
| `data/` | Script de téléchargement et fiche des données, **sans données lourdes**. |
| `results/` | Figures, tableaux et exemples générés. |
| `demo/` | Application simple et courte vidéo. |
| `report/` | Rapport final. |
| `docs/` | Licences, fiche du modèle et réflexion éthique. |

### 5.3 Exemple de numérotation des notebooks

```
notebooks/
├── 01_donnees.ipynb
├── 02_baseline.ipynb
├── 03_modele_lora.ipynb
├── 04_evaluation.ipynb
└── 05_demo.ipynb
```

---

## 6. Règles de travail avec Git

| Règle | Détail |
|---|---|
| 🚫 **Pas de fichiers lourds** | Ne pas déposer les gros fichiers de données ou de modèles dans Git (utiliser un `.gitignore`). |
| 📝 **Commits réguliers** | Faire des commits fréquents avec des messages précis. |
| 📌 **Issues** | Utiliser les issues pour répartir les tâches. |
| 👥 **Contribution visible** | Chaque membre doit contribuer de manière visible. |

**Exemples de messages de commit précis :**

```
data: ajout du script de téléchargement Wikimedia Commons
data: redimensionnement 512x512 et suppression des doublons
train: première LoRA rang 4, 500 étapes
eval: comparaison des rangs 4 / 8 / 16
demo: curseur d'intensité LoRA dans l'application
```

---

## 7. Checklist

### Données
- [ ] 20 à 50 images collectées, un seul domaine/style
- [ ] Licence vérifiée pour chaque image (`docs/`)
- [ ] Légende courte et descriptive pour chaque image
- [ ] Images redimensionnées en 512 × 512
- [ ] Doublons, filigranes et images trop semblables supprimés
- [ ] 5 à 10 images réservées pour le test de généralisation

### Expériences
- [ ] Baseline (modèle de base sans LoRA)
- [ ] Première LoRA simple
- [ ] Comparaison de plusieurs rangs
- [ ] Comparaison de plusieurs nombres d'étapes
- [ ] Paramètres enregistrés dans `configs/`

### Évaluation
- [ ] Respect du texte
- [ ] Coût (temps, mémoire)
- [ ] Surapprentissage
- [ ] Figures et tableaux dans `results/`

### Livrables
- [ ] `README.md` complet
- [ ] Démo (application + courte vidéo)
- [ ] Rapport final
- [ ] Fiche du modèle et réflexion éthique
