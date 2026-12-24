"""Démo : écrire un prompt, régler l'intensité de la LoRA, comparer avant / après.

La même graine sert aux deux images : seule la LoRA change entre « avant » et « après ».
Point d'entrée : demo/app.py (voir demo/README.md).
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import yaml
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

DEFAULT_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_NEGATIVE = "blurry, low quality, watermark, text, signature, deformed"
ADAPTER = "zellige"


def read_trigger(prompts_file: str | Path = "configs/prompts.yaml") -> str:
    return yaml.safe_load(Path(prompts_file).read_text(encoding="utf-8"))["trigger"]


def with_trigger(prompt: str, trigger: str, add: bool) -> str:
    """Ajoute le jeton de style en tête du prompt, sans le doubler."""
    prompt = prompt.strip()
    if not add or prompt.startswith(trigger.strip(" ,")):
        return prompt
    return trigger + prompt


def example_prompts(prompts_file: str | Path = "configs/prompts.yaml") -> list[str]:
    cfg = yaml.safe_load(Path(prompts_file).read_text(encoding="utf-8"))["categories"]
    return [p for cat in ("in_domain", "transfer") for p in cfg[cat]["prompts"]]


class ZelligeDemo:
    """Pipeline Stable Diffusion avec une LoRA activable et réglable."""

    def __init__(self, lora_path: str | Path, model_id: str = DEFAULT_MODEL,
                 prompts_file: str | Path = "configs/prompts.yaml",
                 negative_prompt: str = DEFAULT_NEGATIVE, resolution: int = 512):
        cuda = torch.cuda.is_available()
        self.device = "cuda" if cuda else "cpu"
        dtype = torch.float16 if cuda else torch.float32
        self.pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.load_lora_weights(str(lora_path), adapter_name=ADAPTER)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.to(self.device)
        self.trigger = read_trigger(prompts_file)
        self.negative_prompt = negative_prompt
        self.resolution = resolution
        self.lora_path = str(lora_path)

    def _run(self, prompt: str, seed: int, steps: int, guidance: float, scale: float | None):
        """scale = None : modèle de base (LoRA désactivée)."""
        if scale is None:
            self.pipe.disable_lora()
        else:
            self.pipe.enable_lora()
            self.pipe.set_adapters([ADAPTER], adapter_weights=[float(scale)])
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        t0 = time.perf_counter()
        out = self.pipe(prompt=prompt, negative_prompt=self.negative_prompt,
                        num_inference_steps=int(steps), guidance_scale=float(guidance),
                        height=self.resolution, width=self.resolution, generator=generator)
        flagged = bool((out.nsfw_content_detected or [False])[0])
        return out.images[0], time.perf_counter() - t0, flagged

    def compare(self, prompt: str, scale: float, seed: int, steps: int = 25,
                guidance: float = 7.5, add_trigger: bool = True):
        """Retourne (image de base, image avec LoRA, texte d'information)."""
        full = with_trigger(prompt, self.trigger, add_trigger)
        base, t_base, f_base = self._run(full, seed, steps, guidance, None)
        lora, t_lora, f_lora = self._run(full, seed, steps, guidance, scale)
        info = (f"**Prompt envoyé :** `{full}`  \n"
                f"Graine {int(seed)}, {int(steps)} pas, guidance {guidance} : "
                f"base {t_base:.1f} s, LoRA (intensité {scale:.2f}) {t_lora:.1f} s.")
        if f_base or f_lora:
            info += "  \nUne image a été masquée par le filtre de sécurité du modèle."
        return base, lora, info

    def sweep(self, prompt: str, seed: int, scales=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
              steps: int = 25, guidance: float = 7.5, add_trigger: bool = True):
        """Même prompt et même graine pour plusieurs intensités : liste (image, légende)."""
        full = with_trigger(prompt, self.trigger, add_trigger)
        return [(self._run(full, seed, steps, guidance, s if s > 0 else None)[0], f"intensité {s:.2f}")
                for s in scales]


def build_ui(demo: ZelligeDemo):
    import gradio as gr

    credits = (
        "Modèle de base : Stable Diffusion 1.5 (licence CreativeML OpenRAIL-M). "
        "LoRA entraînée sur 30 photographies de zellige issues de Wikimedia Commons "
        "(CC0, CC BY, CC BY-SA), auteurs crédités dans `docs/licences.csv`. "
        "Les images produites sont générées par un modèle : les présenter comme telles."
    )
    with gr.Blocks(title="Zellige LoRA : avant / après") as ui:
        gr.Markdown("# Zellige LoRA : avant / après\n"
                    "Écrire un prompt, régler l'intensité de la LoRA, comparer le modèle de base "
                    "et le modèle adapté avec la même graine.")
        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(label="Prompt", lines=3,
                                    value="a wall fountain with a tiled arched niche")
                add_trigger = gr.Checkbox(value=True,
                                          label=f"Ajouter le jeton de style « {demo.trigger.strip(' ,')} »")
                scale = gr.Slider(0.0, 1.5, value=0.5, step=0.05,
                                  label="Intensité de la LoRA (0,5 recommandé ; 1 et plus : style plus fort)")
                seed = gr.Number(value=0, precision=0, label="Graine")
                with gr.Accordion("Réglages avancés", open=False):
                    steps = gr.Slider(10, 50, value=25, step=1, label="Nombre de pas")
                    guidance = gr.Slider(1.0, 12.0, value=7.5, step=0.5, label="Guidance")
                compare_btn = gr.Button("Générer avant / après", variant="primary")
                sweep_btn = gr.Button("Balayer l'intensité (0 à 1,5)")
            with gr.Column(scale=2):
                with gr.Row():
                    before = gr.Image(label="Avant : modèle de base", type="pil")
                    after = gr.Image(label="Après : avec LoRA", type="pil")
                info = gr.Markdown()
                gallery = gr.Gallery(label="Balayage d'intensité (même graine)", columns=4, height="auto")
        gr.Examples(example_prompts(), inputs=prompt, label="Exemples de prompts")
        gr.Markdown(f"<small>{credits}</small>")

        compare_btn.click(demo.compare, [prompt, scale, seed, steps, guidance, add_trigger],
                          [before, after, info])
        sweep_btn.click(lambda p, s, st, g, a: demo.sweep(p, s, steps=st, guidance=g, add_trigger=a),
                        [prompt, seed, steps, guidance, add_trigger], gallery)
    return ui
