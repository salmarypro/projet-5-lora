import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler

from lora_zellige.train import diffusion_target, training_loss


def make_scheduler(prediction_type="epsilon"):
    return DDPMScheduler(num_train_timesteps=1000, prediction_type=prediction_type)


def test_loss_without_snr_is_plain_mse():
    sched = make_scheduler()
    pred, target = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)
    t = torch.tensor([10, 900])
    assert torch.isclose(training_loss(pred, target, sched, t, None), F.mse_loss(pred, target))


def test_min_snr_downweights_low_noise_timesteps():
    sched = make_scheduler()
    pred, target = torch.zeros(1, 4, 8, 8), torch.ones(1, 4, 8, 8)
    low_noise = training_loss(pred, target, sched, torch.tensor([5]), snr_gamma=5.0)
    high_noise = training_loss(pred, target, sched, torch.tensor([900]), snr_gamma=5.0)
    # même erreur brute : le pas peu bruité (SNR élevé) doit peser moins
    assert low_noise < high_noise
    assert torch.isclose(high_noise, torch.tensor(1.0))  # SNR < gamma : poids = 1 en epsilon


def test_diffusion_target_epsilon_returns_noise():
    sched = make_scheduler()
    latents, noise = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
    assert torch.equal(diffusion_target(sched, latents, noise, torch.tensor([100])), noise)
