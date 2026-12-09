"""Génération des images d'évaluation, avec ou sans LoRA, et mesure du coût.

Usage :
    python -m lora_zellige.generate --config configs/baseline.yaml
    python -m lora_zellige.generate --config configs/baseline.yaml \
        --lora-path outputs/r8_s500 --lora-scale 0.8 --run-name r8_s500_scale0.8

Sorties :
    results/samples/<run>/<catégorie>/<prompt>_s<seed>.png   (non versionnées)
    results/samples/<run>/generations.csv
    results/tables/<run>_cost.json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

from lora_zellige.prompts import build_jobs


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def pick_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def load_pipeline(model_cfg: dict, lora_cfg: dict, device: str, dtype: torch.dtype):
    pipe = StableDiffusionPipeline.from_pretrained(model_cfg["id"], torch_dtype=dtype)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    if lora_cfg.get("path"):
        pipe.load_lora_weights(lora_cfg["path"], adapter_name="zellige")
        pipe.set_adapters(["zellige"], adapter_weights=[float(lora_cfg.get("scale", 1.0))])
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--run-name", help="remplace run_name de la config")
    parser.add_argument("--lora-path", help="remplace lora.path")
    parser.add_argument("--lora-scale", type=float, help="remplace lora.scale")
    parser.add_argument("--limit", type=int, help="ne générer que N images (test rapide)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.lora_path:
        cfg["lora"]["path"] = args.lora_path
    if args.lora_scale is not None:
        cfg["lora"]["scale"] = args.lora_scale
    run_name = args.run_name or cfg["run_name"]
    gen = cfg["generation"]

    jobs, _ = build_jobs(gen["prompts_file"])
    if args.limit:
        jobs = jobs[: args.limit]

    device, dtype = pick_device()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    sync(device)
    t0 = time.perf_counter()
    pipe = load_pipeline(cfg["model"], cfg["lora"], device, dtype)
    sync(device)
    load_seconds = time.perf_counter() - t0

    run_dir = Path(cfg["output"]["samples_dir"]) / run_name
    rows = []
    for i, job in enumerate(jobs, 1):
        out = run_dir / job.category / job.filename
        out.parent.mkdir(parents=True, exist_ok=True)
        generator = torch.Generator(device=device).manual_seed(job.seed)

        sync(device)
        t = time.perf_counter()
        result = pipe(
            prompt=job.prompt,
            negative_prompt=gen["negative_prompt"],
            num_inference_steps=gen["steps"],
            guidance_scale=gen["guidance_scale"],
            height=cfg["model"]["resolution"],
            width=cfg["model"]["resolution"],
            generator=generator,
        )
        sync(device)
        seconds = time.perf_counter() - t

        result.images[0].save(out)
        nsfw = bool((result.nsfw_content_detected or [False])[0])
        rows.append({
            "prompt_id": job.prompt_id, "category": job.category, "prompt": job.prompt,
            "seed": job.seed, "reference": job.reference,
            "path": out.relative_to(run_dir).as_posix(), "seconds": round(seconds, 3),
            "nsfw_flag": nsfw,
        })
        print(f"[{i}/{len(jobs)}] {job.filename} ({seconds:.1f} s)")

    pd.DataFrame(rows).to_csv(run_dir / "generations.csv", index=False)

    times = pd.Series([r["seconds"] for r in rows])
    cost = {
        "run_name": run_name,
        "model_id": cfg["model"]["id"],
        "lora_path": cfg["lora"]["path"],
        "lora_scale": cfg["lora"]["scale"] if cfg["lora"]["path"] else 0.0,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "dtype": str(dtype).removeprefix("torch."),
        "steps": gen["steps"],
        "n_images": len(rows),
        "load_seconds": round(load_seconds, 2),
        # la première image inclut le préchauffage : on l'exclut de la moyenne
        "seconds_per_image_mean": round(float(times.iloc[1:].mean() if len(times) > 1 else times.mean()), 3),
        "seconds_total": round(float(times.sum()), 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if device == "cuda" else None,
        "nsfw_flags": int(sum(r["nsfw_flag"] for r in rows)),
        "config": cfg,
    }
    tables = Path(cfg["output"]["tables_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    (tables / f"{run_name}_cost.json").write_text(
        json.dumps(cost, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in cost.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
