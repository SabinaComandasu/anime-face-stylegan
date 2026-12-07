import os
import random

import numpy as np
import torch

from .config import TrainConfig
from .models import build_models


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def requires_grad(model, flag):
    for p in model.parameters():
        p.requires_grad_(flag)


@torch.no_grad()
def ema_update(ema, model, beta):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.lerp_(p, 1.0 - beta)
    for be, b in zip(ema.buffers(), model.buffers()):
        be.copy_(b)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def load_generator(run_dir, device="cuda"):
    """Load the generator of a run (EMA weights if available) in eval mode."""
    path = os.path.join(run_dir, "generator.pt")
    if not os.path.exists(path):
        path = os.path.join(run_dir, "last.pt")
    ck = torch.load(path, map_location=device)
    cfg = TrainConfig(**ck["cfg"])
    G, _ = build_models(cfg)
    state = ck.get("G_ema") or ck["G"]
    G.load_state_dict(state)
    return G.to(device).eval(), cfg
