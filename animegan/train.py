"""Train a GAN on the Anime Face Dataset.

    python -m animegan.train --model dcgan --run_name dcgan --data_root <dir>
    python -m animegan.train --model stylegan --run_name stylegan --data_root <dir>
    python -m animegan.train --model stylegan --run_name stylegan_perc --perceptual_weight 1.0 --data_root <dir>

Re-running the same command resumes from `<out_dir>/<run_name>/last.pt`.
Outputs per run: config.json, losses.csv, epochs.csv, samples/epoch_XXX.png,
last.pt (full checkpoint) and generator.pt (final generator weights).
"""
import argparse
import copy
import csv
import json
import os
import shutil
import time
from dataclasses import asdict, fields

import torch

from .config import PRESETS, TrainConfig
from .data import make_loader
from .losses import d_logistic_loss, g_nonsaturating_loss, r1_penalty
from .models import build_models
from .utils import count_params, ema_update, requires_grad, seed_everything
from .viz import save_grid

LOSS_COLUMNS = ["step", "epoch", "d_loss", "g_loss", "r1", "perceptual", "d_x", "d_g_z", "seconds"]
EPOCH_COLUMNS = ["epoch", "step", "epoch_seconds", "total_seconds"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(TrainConfig):
        p.add_argument(f"--{f.name}", type=type(f.default), default=None)
    args = p.parse_args(argv)
    cfg = TrainConfig(model=args.model or TrainConfig.model)
    for k, v in PRESETS[cfg.model].items():
        setattr(cfg, k, v)
    for k, v in vars(args).items():
        if v is not None:
            setattr(cfg, k, v)
    return cfg


def _csv_writer(path, header):
    new = not os.path.exists(path)
    f = open(path, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(header)
    return f, w


def _sync(src, dst):
    """Copy a run folder; a failure (e.g. Google Drive disconnected) only prints a warning."""
    try:
        shutil.copytree(src, dst, dirs_exist_ok=True)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"warning: could not copy {src} -> {dst}: {e}")
        return False


def train(cfg):
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not os.environ.get("ALLOW_CPU"):
        raise SystemExit("No GPU available: training on CPU would take days. In Colab select "
                         "Runtime > Change runtime type > T4 GPU (set ALLOW_CPU=1 to force CPU).")
    torch.backends.cudnn.benchmark = True

    run_dir = os.path.join(cfg.out_dir, cfg.run_name)
    sync_dir = os.path.join(cfg.sync_dir, cfg.run_name) if cfg.sync_dir else ""
    if sync_dir and not os.path.exists(os.path.join(run_dir, "last.pt")) \
            and os.path.exists(os.path.join(sync_dir, "last.pt")):
        print(f"[{cfg.run_name}] restoring run folder from {sync_dir}")
        _sync(sync_dir, run_dir)
    os.makedirs(os.path.join(run_dir, "samples"), exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    loader = make_loader(cfg.data_root, cfg.batch_size, cfg.image_size, cfg.num_workers, cfg.seed,
                         bool(cfg.hflip), bool(cfg.dedupe))
    G, D = build_models(cfg)
    G, D = G.to(device), D.to(device)
    G_ema = copy.deepcopy(G).eval() if cfg.ema_beta > 0 else None
    opt_g = torch.optim.Adam(G.parameters(), lr=cfg.lr_g, betas=(cfg.beta1, cfg.beta2))
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg.lr_d, betas=(cfg.beta1, cfg.beta2))
    perc = None
    if cfg.perceptual_weight > 0:
        from .perceptual import VGGFeatureMatchingLoss
        perc = VGGFeatureMatchingLoss().to(device)
    print(f"[{cfg.run_name}] G params: {count_params(G) / 1e6:.2f}M, D params: {count_params(D) / 1e6:.2f}M, "
          f"{len(loader.dataset)} images, {len(loader)} steps/epoch, device={device}")

    step, start_epoch, elapsed = 0, 0, 0.0
    ckpt_path = os.path.join(run_dir, "last.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        G.load_state_dict(ck["G"])
        D.load_state_dict(ck["D"])
        if G_ema is not None:
            G_ema.load_state_dict(ck["G_ema"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        step, start_epoch, elapsed = ck["step"], ck["epoch"] + 1, ck["elapsed"]
        print(f"[{cfg.run_name}] resumed from epoch {start_epoch} (step {step})")
    if start_epoch >= cfg.epochs:
        print(f"[{cfg.run_name}] already trained for {cfg.epochs} epochs")
        return run_dir

    fixed_z = torch.randn(cfg.n_sample, cfg.z_dim, generator=torch.Generator().manual_seed(1234)).to(device)
    sampler = G_ema if G_ema is not None else G
    loss_file, loss_log = _csv_writer(os.path.join(run_dir, "losses.csv"), LOSS_COLUMNS)
    epoch_file, epoch_log = _csv_writer(os.path.join(run_dir, "epochs.csv"), EPOCH_COLUMNS)

    for epoch in range(start_epoch, cfg.epochs):
        G.train()
        D.train()
        t0 = time.time()
        for real in loader:
            real = real.to(device, non_blocking=True)
            b = real.size(0)

            # ---- discriminator step ----
            requires_grad(G, False)
            requires_grad(D, True)
            with torch.no_grad():
                fake = G(torch.randn(b, cfg.z_dim, device=device), mix_prob=cfg.mix_prob)
            real_logits, fake_logits = D(real), D(fake)
            d_loss = d_logistic_loss(real_logits, fake_logits)
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()

            r1_val = float("nan")
            if cfg.r1_gamma > 0 and step % cfg.r1_every == 0:  # lazy R1 regularisation
                real_r = real.detach().requires_grad_(True)
                r1 = r1_penalty(D(real_r), real_r)
                opt_d.zero_grad(set_to_none=True)
                (cfg.r1_gamma / 2 * r1 * cfg.r1_every).backward()
                opt_d.step()
                r1_val = r1.item()

            # ---- generator step ----
            requires_grad(G, True)
            requires_grad(D, False)
            fake = G(torch.randn(b, cfg.z_dim, device=device), mix_prob=cfg.mix_prob)
            g_adv = g_nonsaturating_loss(D(fake))
            g_loss = g_adv
            perc_val = float("nan")
            if perc is not None:
                p = perc(fake, real)
                g_loss = g_loss + cfg.perceptual_weight * p
                perc_val = p.item()
            opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            opt_g.step()

            if G_ema is not None:
                ema_update(G_ema, G, min(cfg.ema_beta, (1 + step) / (10 + step)))

            if step % cfg.log_every == 0:
                loss_log.writerow([
                    step, epoch, d_loss.item(), g_adv.item(), r1_val, perc_val,
                    torch.sigmoid(real_logits).mean().item(), torch.sigmoid(fake_logits).mean().item(),
                    round(elapsed + time.time() - t0, 1),
                ])
                loss_file.flush()
            step += 1

        epoch_time = time.time() - t0
        elapsed += epoch_time
        sampler.eval()
        with torch.no_grad():
            save_grid(sampler(fixed_z, noise_mode="const"),
                      os.path.join(run_dir, "samples", f"epoch_{epoch + 1:03d}.png"))
        epoch_log.writerow([epoch + 1, step, round(epoch_time, 1), round(elapsed, 1)])
        epoch_file.flush()

        tmp = ckpt_path + ".tmp"
        torch.save({
            "G": G.state_dict(), "D": D.state_dict(),
            "G_ema": G_ema.state_dict() if G_ema is not None else None,
            "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
            "step": step, "epoch": epoch, "elapsed": elapsed, "cfg": asdict(cfg),
        }, tmp)
        os.replace(tmp, ckpt_path)
        print(f"[{cfg.run_name}] epoch {epoch + 1}/{cfg.epochs}  step {step}  "
              f"D {d_loss.item():.3f}  G {g_adv.item():.3f}  {epoch_time:.0f}s")
        if sync_dir:
            _sync(run_dir, sync_dir)

        if cfg.max_minutes > 0 and elapsed / 60 >= cfg.max_minutes:
            print(f"[{cfg.run_name}] time budget reached; re-run the same command to continue")
            break

    loss_file.close()
    epoch_file.close()
    if epoch + 1 >= cfg.epochs:
        torch.save({"G": sampler.state_dict(), "cfg": asdict(cfg)}, os.path.join(run_dir, "generator.pt"))
        if sync_dir:
            _sync(run_dir, sync_dir)
    return run_dir


if __name__ == "__main__":
    train(parse_args())
