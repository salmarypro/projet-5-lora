"""Entraînement d'une LoRA sur l'UNet de Stable Diffusion 1.5.

Usage :
    python -m lora_zellige.train --config configs/train_r8_s500.yaml
    python -m lora_zellige.train --config configs/train_r8_s500.yaml --rank 16 --run-name r16_s500

Choix d'implémentation :
- Seul l'UNet reçoit des adaptateurs LoRA (projections d'attention). Encodeur de texte et VAE gelés.
- Latents et embeddings de texte sont pré-calculés une fois (avec et sans miroir), puis le VAE
  et l'encodeur de texte sont libérés : moins de VRAM et des étapes plus rapides.
- Poids de l'UNet en fp16, paramètres LoRA en fp32 (stabilité de l'optimisation).
- Perte de validation sur les 8 images de test avec bruit et pas de temps fixes : courbe
  directement comparable entre runs, principal indicateur de surapprentissage.

Sorties :
    outputs/<run>/step_<n>/pytorch_lora_weights.safetensors   (hors Git)
    results/tables/<run>_train.json, results/tables/<run>_loss.csv
    results/figures/<run>_loss.png
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params, compute_snr
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from PIL import Image, ImageOps
from transformers import CLIPTextModel, CLIPTokenizer


# --------------------------------------------------------------------------- données
def read_metadata(folder: str | Path) -> list[dict]:
    lines = Path(folder, "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def image_tensor(path: Path, resolution: int, flip: bool) -> torch.Tensor:
    """Image -> tenseur (3, H, W) dans [-1, 1]."""
    img = Image.open(path).convert("RGB")
    if img.size != (resolution, resolution):
        img = ImageOps.fit(img, (resolution, resolution), method=Image.LANCZOS)
    if flip:
        img = ImageOps.mirror(img)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


@torch.no_grad()
def encode_images(vae, paths, resolution, flip, device, batch_size=4) -> torch.Tensor:
    out = []
    for i in range(0, len(paths), batch_size):
        x = torch.stack([image_tensor(p, resolution, flip) for p in paths[i:i + batch_size]])
        dist = vae.encode(x.to(device, vae.dtype)).latent_dist
        out.append((dist.mean * vae.config.scaling_factor).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def encode_texts(tokenizer, text_encoder, texts, device) -> torch.Tensor:
    ids = tokenizer(texts, padding="max_length", max_length=tokenizer.model_max_length,
                    truncation=True, return_tensors="pt").input_ids
    return text_encoder(ids.to(device))[0].float().cpu()


# --------------------------------------------------------------------------- pertes
def diffusion_target(scheduler, latents, noise, timesteps):
    kind = scheduler.config.prediction_type
    if kind == "epsilon":
        return noise
    if kind == "v_prediction":
        return scheduler.get_velocity(latents, noise, timesteps)
    raise ValueError(f"prediction_type non géré : {kind}")


def training_loss(pred, target, scheduler, timesteps, snr_gamma):
    if snr_gamma is None:
        return F.mse_loss(pred.float(), target.float())
    # Min-SNR (Hang et al., 2023) : limite le poids des pas de temps peu bruités
    snr = compute_snr(scheduler, timesteps)
    weights = torch.clamp(snr, max=snr_gamma)
    weights = weights / snr if scheduler.config.prediction_type == "epsilon" else weights / (snr + 1)
    loss = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=[1, 2, 3])
    return (loss * weights).mean()


@torch.no_grad()
def validation_loss(unet, scheduler, latents, embeds, timesteps, seed, device, dtype, accelerator):
    """MSE moyenne sur les images de test, avec bruit et pas de temps fixes (déterministe)."""
    gen = torch.Generator().manual_seed(seed)
    total, count = 0.0, 0
    unet.eval()
    for t in timesteps:
        noise = torch.randn(latents.shape, generator=gen)
        ts = torch.full((len(latents),), t, dtype=torch.long)
        noisy = scheduler.add_noise(latents, noise, ts)
        with accelerator.autocast():
            pred = unet(noisy.to(device, dtype), ts.to(device), embeds.to(device, dtype)).sample
        target = diffusion_target(scheduler, latents, noise, ts).to(device)
        total += F.mse_loss(pred.float(), target.float(), reduction="sum").item()
        count += target.numel()
    unet.train()
    return total / count


# --------------------------------------------------------------------------- sauvegarde
def save_lora(accelerator, unet, lora_config, path: Path, cfg: dict) -> float:
    """Enregistre les poids LoRA au format diffusers ; retourne la taille en Mo."""
    model = accelerator.unwrap_model(unet)
    state = convert_state_dict_to_diffusers(get_peft_model_state_dict(model))
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(path), unet_lora_layers=state, safe_serialization=True,
        unet_lora_adapter_metadata=lora_config.to_dict(),
    )
    (path / "train_config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return (path / "pytorch_lora_weights.safetensors").stat().st_size / 1024**2


def plot_loss(log: pd.DataFrame, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(log["step"], log["train_loss"], color="0.8", lw=0.8, label="entraînement (brut)")
    ax.plot(log["step"], log["train_loss"].ewm(alpha=0.05).mean(), lw=1.5,
            label="entraînement (moyenne mobile)")
    val = log.dropna(subset=["val_loss"])
    ax2 = ax.twinx()
    ax2.plot(val["step"], val["val_loss"], "o-", color="tab:red", ms=3, label="validation (8 images de test)")
    ax.set_xlabel("étape")
    ax.set_ylabel("perte d'entraînement (pondérée Min-SNR)")
    ax2.set_ylabel("perte de validation (MSE)", color="tab:red")
    for axis in (ax, ax2):
        axis.ticklabel_format(axis="y", useOffset=False)
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, fontsize=8, loc="upper right")
    ax.set_title(title)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- principal
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_r8_s500.yaml")
    parser.add_argument("--run-name")
    parser.add_argument("--rank", type=int, help="remplace lora.rank (et lora.alpha = rang)")
    parser.add_argument("--max-steps", type=int, help="remplace train.max_steps")
    parser.add_argument("--save-steps", type=int, nargs="+", help="remplace logging.save_steps")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.rank:
        cfg["lora"]["rank"] = cfg["lora"]["alpha"] = args.rank
    if args.max_steps:
        cfg["train"]["max_steps"] = args.max_steps
    if args.save_steps:
        cfg["logging"]["save_steps"] = args.save_steps
    if args.run_name:
        cfg["run_name"] = args.run_name
    run, tcfg, lcfg, logcfg = cfg["run_name"], cfg["train"], cfg["lora"], cfg["logging"]
    save_steps = sorted(set(logcfg["save_steps"]) | {tcfg["max_steps"]})

    cuda = torch.cuda.is_available()
    mixed = tcfg["mixed_precision"] if cuda else "no"
    accelerator = Accelerator(mixed_precision=mixed,
                              gradient_accumulation_steps=tcfg["gradient_accumulation_steps"])
    device = accelerator.device
    weight_dtype = torch.float16 if mixed == "fp16" else torch.float32
    set_seed(tcfg["seed"])

    # --- modèles gelés
    mid = cfg["model"]["id"]
    tokenizer = CLIPTokenizer.from_pretrained(mid, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(mid, subfolder="text_encoder").to(device).requires_grad_(False)
    vae = AutoencoderKL.from_pretrained(mid, subfolder="vae").to(device).requires_grad_(False)
    unet = UNet2DConditionModel.from_pretrained(mid, subfolder="unet", torch_dtype=weight_dtype)
    unet.requires_grad_(False)
    scheduler = DDPMScheduler.from_pretrained(mid, subfolder="scheduler")

    # --- pré-calcul des latents et des embeddings, puis libération du VAE et de l'encodeur
    res = cfg["model"]["resolution"]
    train_meta, test_meta = read_metadata(cfg["data"]["train_dir"]), read_metadata(cfg["data"]["test_dir"])
    train_paths = [Path(cfg["data"]["train_dir"], m["file_name"]) for m in train_meta]
    test_paths = [Path(cfg["data"]["test_dir"], m["file_name"]) for m in test_meta]

    train_lat = [encode_images(vae, train_paths, res, False, device)]
    if tcfg["random_flip"]:
        train_lat.append(encode_images(vae, train_paths, res, True, device))
    train_lat = torch.stack(train_lat)                                   # (n_flip, N, 4, h, w)
    train_emb = encode_texts(tokenizer, text_encoder, [m["text"] for m in train_meta], device)
    test_lat = encode_images(vae, test_paths, res, False, device)
    test_emb = encode_texts(tokenizer, text_encoder, [m["text"] for m in test_meta], device)
    del vae, text_encoder
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # --- LoRA
    unet.to(device, dtype=weight_dtype)
    lora_config = LoraConfig(r=lcfg["rank"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
                             init_lora_weights="gaussian", target_modules=lcfg["target_modules"])
    unet.add_adapter(lora_config)
    if weight_dtype == torch.float16:
        cast_training_params(unet, dtype=torch.float32)
    if tcfg["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()
    params = [p for p in unet.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in unet.parameters())

    optimizer = torch.optim.AdamW(params, lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    lr_scheduler = get_scheduler(tcfg["lr_scheduler"], optimizer=optimizer,
                                 num_warmup_steps=tcfg["warmup_steps"],
                                 num_training_steps=tcfg["max_steps"])
    unet, optimizer = accelerator.prepare(unet, optimizer)

    # --- boucle
    n_flip, n_img = train_lat.shape[:2]
    rng = np.random.default_rng(tcfg["seed"])
    order: list[tuple[int, int]] = []
    out_dir = Path(cfg["output"]["dir"]) / run
    log, sizes = [], {}
    step, micro_losses, train_seconds = 0, [], 0.0
    val0 = validation_loss(unet, scheduler, test_lat, test_emb, logcfg["val_timesteps"],
                           logcfg["val_seed"], device, weight_dtype, accelerator)
    log.append({"step": 0, "train_loss": np.nan, "grad_norm": np.nan, "lr": 0.0, "val_loss": val0})
    print(f"étape 0 : perte de validation {val0:.5f} | paramètres entraînables {n_trainable:,}")

    unet.train()
    while step < tcfg["max_steps"]:
        t0 = time.perf_counter()
        if len(order) < tcfg["batch_size"]:               # nouvelle époque : (miroir, image) mélangés
            order += [tuple(x) for x in rng.permutation([(f, i) for f in range(n_flip) for i in range(n_img)])]
        batch, order = order[:tcfg["batch_size"]], order[tcfg["batch_size"]:]
        flips, idx = zip(*batch)

        with accelerator.accumulate(unet):
            latents = train_lat[list(flips), list(idx)].to(device, weight_dtype)
            embeds = train_emb[list(idx)].to(device, weight_dtype)
            noise = torch.randn_like(latents)
            if tcfg["noise_offset"]:
                noise += tcfg["noise_offset"] * torch.randn(latents.shape[0], latents.shape[1], 1, 1,
                                                            device=device, dtype=latents.dtype)
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (latents.shape[0],),
                                      device=device).long()
            noisy = scheduler.add_noise(latents, noise, timesteps)
            with accelerator.autocast():
                pred = unet(noisy, timesteps, embeds).sample
            loss = training_loss(pred, diffusion_target(scheduler, latents, noise, timesteps),
                                 scheduler, timesteps, tcfg["snr_gamma"])
            accelerator.backward(loss)
            grad_norm = None
            if accelerator.sync_gradients:
                grad_norm = accelerator.clip_grad_norm_(params, tcfg["max_grad_norm"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        micro_losses.append(loss.item())
        if cuda:
            torch.cuda.synchronize()
        train_seconds += time.perf_counter() - t0

        if not accelerator.sync_gradients:
            continue
        lr_scheduler.step()
        step += 1
        row = {"step": step, "train_loss": float(np.mean(micro_losses)),
               "grad_norm": float(grad_norm) if grad_norm is not None else np.nan,
               "lr": lr_scheduler.get_last_lr()[0], "val_loss": np.nan}
        micro_losses = []
        if step % logcfg["eval_every"] == 0 or step == tcfg["max_steps"]:
            row["val_loss"] = validation_loss(unet, scheduler, test_lat, test_emb, logcfg["val_timesteps"],
                                              logcfg["val_seed"], device, weight_dtype, accelerator)
            print(f"étape {step} : entraînement {row['train_loss']:.5f} | validation {row['val_loss']:.5f}"
                  f" | norme du gradient {row['grad_norm']:.4f}")
        log.append(row)
        if step in save_steps:
            sizes[step] = save_lora(accelerator, unet, lora_config, out_dir / f"step_{step}", cfg)
            print(f"poids enregistrés : {out_dir / f'step_{step}'} ({sizes[step]:.2f} Mo)")

    # --- bilan
    log_df = pd.DataFrame(log)
    tables, figures = Path(cfg["output"]["tables_dir"]), Path(cfg["output"]["figures_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    log_df.to_csv(tables / f"{run}_loss.csv", index=False)
    plot_loss(log_df, figures / f"{run}_loss.png",
              f"{run} : rang {lcfg['rank']}, {tcfg['max_steps']} étapes")

    val = log_df.dropna(subset=["val_loss"])
    best = val.loc[val["val_loss"].idxmin()]
    summary = {
        "run_name": run,
        "rank": lcfg["rank"], "alpha": lcfg["alpha"], "max_steps": tcfg["max_steps"],
        "batch_size": tcfg["batch_size"] * tcfg["gradient_accumulation_steps"],
        "epochs": round(tcfg["max_steps"] * tcfg["batch_size"] * tcfg["gradient_accumulation_steps"]
                        / (n_flip * n_img), 2),
        "trainable_params": n_trainable,
        "trainable_pct": round(100 * n_trainable / n_total, 4),
        "adapter_size_mb": {str(k): round(v, 2) for k, v in sizes.items()},
        "train_seconds": round(train_seconds, 1),
        "seconds_per_step": round(train_seconds / tcfg["max_steps"], 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if cuda else None,
        "device": torch.cuda.get_device_name(0) if cuda else platform.processor(),
        "mixed_precision": mixed,
        "val_loss_initial": round(val0, 6),
        "val_loss_final": round(float(val["val_loss"].iloc[-1]), 6),
        "val_loss_best": round(float(best["val_loss"]), 6),
        "val_loss_best_step": int(best["step"]),
        "train_loss_last50": round(float(log_df["train_loss"].tail(50).mean()), 6),
        "checkpoints": {str(s): str(out_dir / f"step_{s}") for s in save_steps},
        "config": cfg,
    }
    (tables / f"{run}_train.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
