"""Training configuration and per-model presets.

Every value used in an experiment is stored in `<run_dir>/config.json`, so each
run can be reproduced exactly.
"""
from dataclasses import dataclass


@dataclass
class TrainConfig:
    run_name: str = "stylegan"
    model: str = "stylegan"          # dcgan | stylegan | stylegan_small
    data_root: str = "data"
    out_dir: str = "runs"
    image_size: int = 64
    batch_size: int = 64
    epochs: int = 30
    z_dim: int = 256                 # also the W dimension for StyleGAN
    lr_g: float = 0.002
    lr_d: float = 0.002
    beta1: float = 0.0
    beta2: float = 0.99
    r1_gamma: float = 1.0            # R1 gradient penalty weight (0 = off)
    r1_every: int = 16               # lazy regularisation interval
    mix_prob: float = 0.9            # style-mixing probability during training
    ema_beta: float = 0.999          # generator EMA decay (0 = no EMA)
    perceptual_weight: float = 0.0   # VGG feature-matching loss weight (0 = off)
    hflip: int = 1                   # random horizontal flip augmentation
    dedupe: int = 0                  # 0 = use the download as-is (every image appears twice),
                                     # kept at 0 so all reported runs see the same data
    sync_dir: str = ""               # if set, the run folder is copied here after every epoch
                                     # (e.g. Google Drive) and restored from here on resume
    seed: int = 42
    num_workers: int = 2
    log_every: int = 50
    n_sample: int = 64
    max_minutes: float = 0.0         # stop after this much training time (0 = no limit)


# Values applied on top of the defaults for each model type. Command-line
# arguments override these.
PRESETS = {
    "dcgan": dict(z_dim=128, lr_g=2e-4, lr_d=2e-4, beta1=0.5, beta2=0.999,
                  r1_gamma=0.0, mix_prob=0.0, ema_beta=0.0),
    "stylegan": dict(),
    "stylegan_small": dict(),
}
