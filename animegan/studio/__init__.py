"""Chibi Studio: a web tool for creating and editing faces with the trained StyleGAN.

Run it on its own (opens a browser tab):

    python -m animegan.studio --ckpt colab_checkpoints/stylegan

or from a notebook, with a generator that is already loaded:

    from animegan.studio import launch_studio
    launch_studio(G)

The page (static/index.html) talks to a small JSON/PNG API served by FastAPI:

    GET /api/info                 model facts and the names of the edit directions
    GET /api/face?...             one face as PNG (see FaceParams for the query fields)
    GET /api/morph?...            an animated GIF that morphs face A into face B
    GET /api/sheet?seeds=1,2,3    a PNG contact sheet of several faces
"""
import io
import threading
from pathlib import Path

import torch
from PIL import Image

from ..viz import to_unit

STATIC = Path(__file__).parent / "static"

# The generator has two style layers per resolution: 4, 8, 16, 32, 64 px.
# "Borrow from face B" replaces one group of layers with face B's styles.
MIX_GROUPS = {
    "none": None,
    "coarse": (0, 4),   # 4-8 px: head pose, face shape, hair outline
    "middle": (4, 6),   # 16 px: eyes, hairstyle details
    "fine": (6, 10),    # 32-64 px: colors and texture
}

# Names for the top principal directions of W (GANSpace). Chosen by looking at
# what each direction changes on many seeds; negative -> positive.
DIRECTIONS = [
    {"name": "Hair brightness", "low": "dark", "high": "light"},
    {"name": "Hair color", "low": "blue", "high": "brown / red"},
    {"name": "Color palette", "low": "cool", "high": "pink / purple"},
    {"name": "Head pose", "low": "tilted", "high": "straight"},
    {"name": "Face shape", "low": "sharp", "high": "soft"},
    {"name": "Expression", "low": "open mouth", "high": "calm"},
]


class Studio:
    """Holds the generator and the edit directions; every method is thread-safe."""

    def __init__(self, G, n_pca_samples=20000, model_info=None):
        if not hasattr(G, "mapping"):
            raise ValueError("The studio needs a StyleGAN generator (it works in W space)")
        self.G = G.eval()
        self.device = next(G.parameters()).device
        self.lock = threading.Lock()
        self.info = dict(model_info or {})
        k = len(DIRECTIONS)
        with torch.no_grad():
            z = torch.randn(n_pca_samples, G.z_dim, generator=torch.Generator().manual_seed(0))
            w = G.mapping_net(z.to(self.device))
            _, S, V = torch.pca_lowrank(w, q=k, center=True)
        self.directions = V.T                              # [k, w_dim]
        self.stds = S / (n_pca_samples - 1) ** 0.5         # spread of W along each direction

    # ---- latent helpers -------------------------------------------------
    def _z(self, seed):
        g = torch.Generator().manual_seed(int(seed) % (2 ** 31))
        return torch.randn(1, self.G.z_dim, generator=g).to(self.device)

    def _ws(self, seed, psi, seed2=None, mix="none", edits=(), variation=None):
        G = self.G
        ws = G.mapping(self._z(seed), psi=psi)
        group = MIX_GROUPS.get(mix)
        if group and seed2 is not None:
            a, b = group
            ws[:, a:b] = G.mapping(self._z(seed2), psi=psi)[:, a:b]
        for i, amount in enumerate(edits[: len(DIRECTIONS)]):
            if amount:
                ws = ws + (float(amount) * self.stds[i] * self.directions[i]).view(1, 1, -1)
        if variation:
            # A small random step in W: a face that looks like this one, but not the same.
            g = torch.Generator().manual_seed(int(variation))
            step = torch.randn(len(DIRECTIONS), generator=g).to(self.device) * 0.6
            ws = ws + (step[:, None] * self.stds[:, None] * self.directions).sum(0).view(1, 1, -1)
        return ws

    def _image(self, ws, size):
        with torch.no_grad():
            x = to_unit(self.G.synthesis(ws, noise_mode="const"))[0]
        img = Image.fromarray((x.permute(1, 2, 0).numpy() * 255).round().astype("uint8"))
        return img.resize((size, size), Image.LANCZOS) if size != img.width else img

    # ---- public API -----------------------------------------------------
    def face(self, size=256, **params):
        with self.lock:
            return self._image(self._ws(**params), size)

    def morph(self, seed, seed_b, psi=0.7, edits=(), frames=24, size=256):
        """Faces on the straight line from face A to face B in W, there and back."""
        with self.lock:
            wa = self._ws(seed, psi, edits=edits)
            wb = self._ws(seed_b, psi, edits=edits)
            ts = [i / (frames - 1) for i in range(frames)]
            ts = [t * t * (3 - 2 * t) for t in ts]            # ease in and out
            t = torch.tensor(ts, device=self.device).view(-1, 1, 1)
            with torch.no_grad():
                x = to_unit(self.G.synthesis(wa + t * (wb - wa), noise_mode="const"))
            imgs = [Image.fromarray((f.permute(1, 2, 0).numpy() * 255).round().astype("uint8"))
                    .resize((size, size), Image.LANCZOS) for f in x]
        return imgs + imgs[-2:0:-1]

    def sheet(self, seeds, psi=0.7, size=128, cols=None, gap=6):
        cols = cols or min(len(seeds), 6)
        rows = (len(seeds) + cols - 1) // cols
        out = Image.new("RGB", (cols * size + (cols + 1) * gap, rows * size + (rows + 1) * gap), (21, 19, 46))
        for i, s in enumerate(seeds):
            img = self.face(size=size, seed=s, psi=psi)
            out.paste(img, (gap + (i % cols) * (size + gap), gap + (i // cols) * (size + gap)))
        return out


def _png(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def create_app(G, model_info=None):
    from fastapi import FastAPI, Query, Response
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    studio = Studio(G, model_info=model_info)
    app = FastAPI(title="Chibi Studio", docs_url=None, redoc_url=None)

    def parse_edits(e):
        vals = []
        for part in (e or "").split(","):
            try:
                vals.append(max(-5.0, min(5.0, float(part))))
            except ValueError:
                vals.append(0.0)
        return vals

    def clamp_psi(psi):
        return max(0.0, min(1.2, psi))

    @app.get("/api/info")
    def info():
        return {
            "directions": DIRECTIONS,
            "mix_groups": list(MIX_GROUPS),
            "resolution": studio.G.resolution,
            "num_ws": studio.G.num_ws,
            **studio.info,
        }

    @app.get("/api/face")
    def face(seed: int = 0, psi: float = 0.7, seed2: int = 1, mix: str = "none", e: str = "",
             var: int = 0, size: int = Query(256, ge=64, le=1024)):
        img = studio.face(size=size, seed=seed, psi=clamp_psi(psi), seed2=seed2, mix=mix,
                          edits=parse_edits(e), variation=var or None)
        return Response(_png(img), media_type="image/png",
                        headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/api/morph")
    def morph(seed: int = 0, seed_b: int = 1, psi: float = 0.7, e: str = "",
              frames: int = Query(24, ge=4, le=60), size: int = Query(256, ge=64, le=512)):
        imgs = studio.morph(seed, seed_b, clamp_psi(psi), parse_edits(e), frames, size)
        buf = io.BytesIO()
        imgs[0].save(buf, "GIF", save_all=True, append_images=imgs[1:], duration=70, loop=0)
        return Response(buf.getvalue(), media_type="image/gif")

    @app.get("/api/sheet")
    def sheet(seeds: str = "1,2,3", psi: float = 0.7, size: int = Query(128, ge=64, le=256)):
        ids = [int(s) for s in seeds.split(",") if s.strip().lstrip("-").isdigit()][:48] or [0]
        return Response(_png(studio.sheet(ids, clamp_psi(psi), size)), media_type="image/png")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


_servers = {}


def launch_studio(G, port=7861, inline=True, height=980, model_info=None):
    """Start the studio in a background thread (safe to call again) and show it."""
    import uvicorn

    old = _servers.pop(port, None)
    if old is not None:
        old.should_exit = True
        old.thread.join(timeout=5)
    info = {"name": "StyleGAN-inspired generator", "params_m": 5.62, "fid": 37.41}
    info.update(model_info or {})
    config = uvicorn.Config(create_app(G, info), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    server.thread = threading.Thread(target=server.run, daemon=True)
    server.thread.start()
    _servers[port] = server
    url = f"http://127.0.0.1:{port}/"
    if inline:
        try:
            from IPython.display import HTML, IFrame, display
            display(HTML(f'<p>Chibi Studio is running at <a href="{url}" target="_blank">{url}</a> '
                         f'(open it in its own tab for the full-size page).</p>'))
            display(IFrame(url, width="100%", height=height))
        except ImportError:
            print(url)
    return url
