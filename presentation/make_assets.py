"""Render face images for the presentation from the StyleGAN checkpoint (CPU, a few seconds)."""
import sys, torch
sys.path.insert(0, ".")
from PIL import Image
from animegan.utils import load_generator
from animegan.viz import to_unit

OUT = "presentation/assets"
G, _ = load_generator("colab_checkpoints/stylegan", "cpu"); G.eval()
torch.manual_seed(0)

def z_for(seed):
    return torch.randn(1, G.z_dim, generator=torch.Generator().manual_seed(seed))

def to_pil(x, size=256):
    img = to_unit(x)[0].permute(1, 2, 0).numpy()
    return Image.fromarray((img * 255).round().astype("uint8")).resize((size, size), Image.LANCZOS)

@torch.no_grad()
def face(seed, psi=0.7, offset=None):
    ws = G.mapping(z_for(seed), psi=psi)
    if offset is not None:
        ws = ws + offset.view(1, 1, -1)
    return to_pil(G.synthesis(ws, noise_mode="const"))

def strip(images, gap=8):
    s = images[0].width
    out = Image.new("RGB", (len(images) * s + (len(images) - 1) * gap, s), "white")
    for i, im in enumerate(images):
        out.paste(im, (i * (s + gap), 0))
    return out

# single faces for the title slide and the GAN diagram
for s in [31, 14, 38, 9, 12, 17, 40, 44, 2, 21]:
    face(s).save(f"{OUT}/face_{s}.png")

# principal directions of W, computed the same way as the explorer
with torch.no_grad():
    w = G.mapping_net(torch.randn(20000, G.z_dim, generator=torch.Generator().manual_seed(0)))
    _, S, V = torch.pca_lowrank(w, q=6, center=True)
    dirs, stds = V.T, S / (20000 - 1) ** 0.5
amounts = [-3, -2, -1, 0, 1, 2, 3]
for k in range(3):
    strip([face(31, offset=a * stds[k] * dirs[k]) for a in amounts]).save(f"{OUT}/explorer_pc{k + 1}.png")
strip([face(14, psi=p) for p in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2]]).save(f"{OUT}/explorer_psi.png")
print("done")
