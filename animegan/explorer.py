"""Interactive latent-space explorer (Gradio).

Controls: seed, truncation psi, style mixing with a second seed, and sliders
along the top principal components of W (GANSpace, Harkonen et al., 2020).

    from animegan.explorer import build_explorer
    build_explorer(G).launch(share=True)
"""
import random

import torch
from PIL import Image

from .viz import to_unit


def _tolerant(slider):
    """Let a slider accept an empty or out-of-range typed value (e.g. while typing a seed).

    Gradio raises an error before the event handler runs in those cases; here an empty
    box falls back to the slider's default and other numbers are clamped to its range.
    """
    original, default = slider.preprocess, slider.value

    def preprocess(payload):
        try:
            payload = float(payload)
        except (TypeError, ValueError):
            payload = default
        return original(min(max(payload, slider.minimum), slider.maximum))

    slider.preprocess = preprocess
    return slider


def build_explorer(G,n_components=6, n_pca_samples=20000, display_size=256):
    import gradio as gr

    if not hasattr(G, "mapping"):
        raise ValueError("The explorer needs a StyleGAN generator (it works in W space)")
    G.eval()
    device = next(G.parameters()).device
    with torch.no_grad():
        w = G.mapping_net(torch.randn(n_pca_samples, G.z_dim, device=device))
        _, S, V = torch.pca_lowrank(w, q=n_components, center=True)
        directions = V.T                                  # [k, w_dim]
        stds = S / (n_pca_samples - 1) ** 0.5             # std along each direction

    def z_for(seed):
        return torch.randn(1, G.z_dim, generator=torch.Generator().manual_seed(int(seed))).to(device)

    @torch.no_grad()
    def render(seed, psi, seed2, cutoff, *pcs):
        ws = G.mapping(z_for(seed), psi=psi)
        cutoff = int(cutoff)
        if cutoff < G.num_ws:
            ws[:, cutoff:] = G.mapping(z_for(seed2), psi=psi)[:, cutoff:]
        offset = sum(float(a) * stds[i] * directions[i] for i, a in enumerate(pcs))
        ws = ws + offset.view(1, 1, -1)
        img = to_unit(G.synthesis(ws, noise_mode="const"))[0]
        img = Image.fromarray((img.permute(1, 2, 0).numpy() * 255).round().astype("uint8"))
        return img.resize((display_size, display_size), Image.LANCZOS)

    with gr.Blocks(title="Anime face latent explorer") as demo:
        gr.Markdown("## Anime face latent explorer\nMove the sliders to explore the StyleGAN W space.")
        with gr.Row():
            with gr.Column():
                seed = gr.Slider(0, 99999, value=0, step=1, label="seed")
                rand = gr.Button("random seed")
                psi = gr.Slider(0.0, 1.2, value=0.7, step=0.05, label="truncation psi")
                seed2 = gr.Slider(0, 99999, value=1, step=1, label="style-mixing seed")
                cutoff = gr.Slider(0, G.num_ws, value=G.num_ws, step=1,
                                   label=f"layers >= cutoff take styles from the mixing seed ({G.num_ws} = no mixing)")
                pcs = [gr.Slider(-5, 5, value=0, step=0.25, label=f"principal direction {i + 1} (in std units)")
                       for i in range(n_components)]
            out = gr.Image(type="pil", label="generated face")
        inputs = [_tolerant(c) for c in (seed, psi, seed2, cutoff, *pcs)]
        for c in inputs:
            c.change(render, inputs, out)
        rand.click(lambda: random.randint(0, 99999), None, seed)
        demo.load(render, inputs, out)
    return demo
