# Démo : avant / après

Application Gradio pour :

1. écrire un prompt ;
2. régler l'intensité de la LoRA (0 = modèle de base, 1 = intensité d'entraînement, jusqu'à 1,5).
   Par défaut : **0,5**, l'intensité recommandée par la phase 5 (style net, respect du texte intact) ;
3. comparer le modèle de base et le modèle adapté, **avec la même graine** : seule la LoRA change.

Un bouton « Balayer l'intensité » génère la même image de 0 à 1,5, pour voir le style apparaître.

## Lancement

Sur Colab (recommandé, GPU T4) : [notebooks/05_demo.ipynb](../notebooks/05_demo.ipynb).
Le notebook récupère la LoRA retenue en phase 5 dans Google Drive et affiche un lien public temporaire.

En local, avec un GPU NVIDIA :

```bash
python demo/app.py --lora outputs/r32_s2000/step_2000   # dossier contenant pytorch_lora_weights.safetensors
```

Sans GPU, l'application fonctionne mais une image prend plusieurs minutes.
Lancer la commande depuis la racine du dépôt (le jeton de style et les exemples sont lus dans
`configs/prompts.yaml`).

## Fichiers

| Fichier | Rôle |
|---|---|
| `app.py` | point d'entrée (arguments `--lora`, `--model`, `--share`, `--port`) |
| `../src/lora_zellige/demo.py` | chargement du modèle, comparaison avant / après, balayage, interface |
| `demo_zellige.mp4` | courte vidéo de démonstration |

## Crédits

Modèle de base : Stable Diffusion 1.5 (licence CreativeML OpenRAIL-M). LoRA entraînée sur
30 photographies de Wikimedia Commons (CC0, CC BY, CC BY-SA) : auteurs et licences dans
[docs/licences.csv](../docs/licences.csv). Les images produites sont générées par un modèle et
doivent être présentées comme telles.
