"""Figures: sample grids, loss curves, interpolations, truncation and style-mixing grids."""
import os

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torchvision.utils as vutils


def to_unit(x):
    return (x.detach().float().cpu().clamp(-1, 1) + 1) / 2


def save_grid(imgs, path, nrow=8):
    vutils.save_image(to_unit(imgs), path, nrow=nrow, padding=2, pad_value=1.0)


def show_grid(imgs, nrow=8, title=None, ax=None, path=None, figsize=None):
    grid = vutils.make_grid(to_unit(imgs), nrow=nrow, padding=2, pad_value=1.0)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize or (nrow * 1.1, grid.shape[1] / grid.shape[2] * nrow * 1.1))
    ax.imshow(grid.permute(1, 2, 0).numpy())
    ax.axis("off")
    if title:
        ax.set_title(title)
    if path:
        ax.figure.savefig(path, bbox_inches="tight", dpi=150)
    return ax


def plot_losses(runs, path=None, window=20):
    """runs: {label: run_dir}. Plots smoothed D loss, G loss and D outputs."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for i, (label, run_dir) in enumerate(runs.items()):
        f = os.path.join(run_dir, "losses.csv")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f)
        color = f"C{i}"
        sm = lambda s: s.rolling(window, min_periods=1).mean()
        axes[0].plot(df.step, sm(df.d_loss), color=color, label=label)
        axes[1].plot(df.step, sm(df.g_loss), color=color, label=label)
        axes[2].plot(df.step, sm(df.d_x), color=color, label=f"{label}: D(x)")
        axes[2].plot(df.step, sm(df.d_g_z), color=color, ls="--", label=f"{label}: D(G(z))")
    for ax, t in zip(axes, ["Discriminator loss", "Generator loss (adversarial)", "Discriminator outputs"]):
        ax.set_title(t)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight", dpi=150)
    return fig


def _device(G):
    return next(G.parameters()).device


def _z(G, n, seed):
    return torch.randn(n, G.z_dim, generator=torch.Generator().manual_seed(seed)).to(_device(G))


def slerp(a, b, t):
    an, bn = a / a.norm(dim=-1, keepdim=True), b / b.norm(dim=-1, keepdim=True)
    omega = torch.acos((an * bn).sum(-1, keepdim=True).clamp(-1, 1))
    so = torch.sin(omega)
    return torch.sin((1 - t) * omega) / so * a + torch.sin(t * omega) / so * b


@torch.no_grad()
def interpolation(G, n_rows=5, steps=10, seed=0):
    """Rows of images interpolating between two random latents (linear in W for
    StyleGAN, spherical in Z for DCGAN). Returns [n_rows*steps, 3, H, W]."""
    z0, z1 = _z(G, n_rows, seed), _z(G, n_rows, seed + 1)
    ts = torch.linspace(0, 1, steps, device=z0.device)
    if hasattr(G, "mapping"):
        w0, w1 = G.mapping(z0)[:, 0], G.mapping(z1)[:, 0]
        w = torch.stack([w0 + (w1 - w0) * t for t in ts], dim=1).reshape(-1, G.w_dim)
        return G.synthesis(w.unsqueeze(1).repeat(1, G.num_ws, 1), noise_mode="const")
    z = torch.stack([slerp(z0, z1, t) for t in ts], dim=1).reshape(-1, G.z_dim)
    return G(z)


@torch.no_grad()
def truncation_images(G, psis, n_seeds=6, seed=0):
    """Rows = seeds, columns = psi values."""
    z = _z(G, n_seeds, seed)
    imgs = torch.stack([G(z, psi=p, noise_mode="const") for p in psis], dim=1)
    return imgs.reshape(-1, *imgs.shape[2:])


STYLE_RANGES = {"coarse (4-8 px)": (0, 4), "middle (16 px)": (4, 6), "fine (32-64 px)": (6, 10)}


@torch.no_grad()
def style_mixing_figure(G, ranges=STYLE_RANGES, n_src=5, n_dst=4, seed=0, psi=0.8, path=None):
    """StyleGAN-style mixing figure: the top row gives the styles copied for the
    chosen layers; the left column gives all other styles."""
    ws_src = G.mapping(_z(G, n_src, seed), psi=psi)
    ws_dst = G.mapping(_z(G, n_dst, seed + 100), psi=psi)
    img_src = G.synthesis(ws_src, "const")
    img_dst = G.synthesis(ws_dst, "const")
    blank = torch.ones_like(img_src[0])
    fig, axes = plt.subplots(1, len(ranges), figsize=(5.5 * len(ranges), 5))
    for ax, (name, (a, b)) in zip(axes, ranges.items()):
        tiles = [blank, *img_src]
        for j in range(n_dst):
            ws = ws_dst[j:j + 1].repeat(n_src, 1, 1)
            ws[:, a:b] = ws_src[:, a:b]
            tiles += [img_dst[j], *G.synthesis(ws, "const")]
        show_grid(torch.stack(tiles), nrow=n_src + 1, ax=ax, title=f"top-row styles: {name}")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight", dpi=150)
    return fig
