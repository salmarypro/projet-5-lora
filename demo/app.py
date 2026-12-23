"""Application de démonstration : python demo/app.py --lora <dossier des poids LoRA> [--share]

Sans GPU, la génération fonctionne mais prend plusieurs minutes par image :
lancer plutôt la démo sur Colab (notebooks/05_demo.ipynb).
"""

from __future__ import annotations

import argparse

from lora_zellige.demo import DEFAULT_MODEL, ZelligeDemo, build_ui


def main() -> None:
    parser = argparse.ArgumentParser(description="Démo avant / après de la LoRA zellige")
    parser.add_argument("--lora", required=True,
                        help="dossier contenant pytorch_lora_weights.safetensors")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="modèle de base")
    parser.add_argument("--share", action="store_true", help="lien public temporaire (Colab)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo = ZelligeDemo(args.lora, model_id=args.model)
    build_ui(demo).queue().launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
