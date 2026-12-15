"""python -m animegan.studio [--ckpt RUN_DIR] [--port 7861] [--no-browser]"""
import argparse
import threading
import webbrowser

import torch

from ..utils import load_generator
from . import create_app


def main():
    p = argparse.ArgumentParser(description="Chibi Studio")
    p.add_argument("--ckpt", default="colab_checkpoints/stylegan", help="run folder with last.pt")
    p.add_argument("--port", type=int, default=7861)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    import uvicorn

    device = "cuda" if torch.cuda.is_available() else "cpu"
    G, _ = load_generator(args.ckpt, device)
    info = {"name": "StyleGAN-inspired generator", "params_m": 5.62, "fid": 37.41}
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Chibi Studio: {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(create_app(G, info), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
