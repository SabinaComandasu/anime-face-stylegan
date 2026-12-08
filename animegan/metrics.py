"""Evaluation metrics, all computed on Inception-v3 pool features (2048-d):

* FID  - Frechet Inception Distance (Heusel et al., 2017)
* KID  - Kernel Inception Distance (Binkowski et al., 2018), unbiased MMD with a cubic kernel
* Precision / Recall - improved P&R with k-NN manifolds (Kynkaanniemi et al., 2019);
  precision ~ fidelity, recall ~ diversity (used for the truncation trade-off)
* Sharpness - mean variance of the Laplacian of the grayscale image
  (a simple no-reference blur measure, used for the perceptual-loss extension)

The Inception network is the FID-compatible one shipped with torchmetrics / torch-fidelity.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from torch.utils.data import DataLoader, Subset

from .data import AnimeFaces

_LAPLACE = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def laplacian_sharpness(x):
    """Per-image variance of the Laplacian, images in [-1, 1] mapped to [0, 1]."""
    x = (x.clamp(-1, 1) + 1) / 2
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    lap = F.conv2d(gray, _LAPLACE.to(x.device, x.dtype))
    return lap.flatten(1).var(dim=1)


def frechet_distance(f1, f2):
    f1, f2 = f1.double().cpu().numpy(), f2.double().cpu().numpy()
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():
        eps = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def kernel_inception_distance(f1, f2, n_subsets=100, subset_size=1000, seed=0):
    f1, f2 = f1.double(), f2.double()
    d = f1.shape[1]
    m = min(subset_size, len(f1), len(f2))
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(n_subsets):
        x = f1[torch.randperm(len(f1), generator=g)[:m]]
        y = f2[torch.randperm(len(f2), generator=g)[:m]]
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        mmd = ((kxx.sum() - kxx.diagonal().sum()) / (m * (m - 1))
               + (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
               - 2 * kxy.mean())
        vals.append(mmd.item())
    return float(np.mean(vals)), float(np.std(vals))


def _knn_radii(f, k, chunk=1000):
    return torch.cat([torch.cdist(c, f).kthvalue(k + 1, dim=1).values for c in f.split(chunk)])


def _coverage(query, ref, ref_radii, chunk=1000):
    hits = [(torch.cdist(c, ref) <= ref_radii[None]).any(dim=1) for c in query.split(chunk)]
    return torch.cat(hits).float().mean().item()


def precision_recall(real, fake, k=3):
    real, fake = real.float(), fake.float()
    precision = _coverage(fake, real, _knn_radii(real, k))
    recall = _coverage(real, fake, _knn_radii(fake, k))
    return precision, recall


class Evaluator:
    """Caches Inception features of `n_real` real images and scores generators against them."""

    def __init__(self, data_root, n_real=10000, device="cuda", batch_size=250, seed=0, num_workers=2):
        from torchmetrics.image.fid import FrechetInceptionDistance
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.inception = FrechetInceptionDistance(feature=2048).inception.to(self.device).eval()
        ds = AnimeFaces(data_root, hflip=False, dedupe=True)
        idx = np.random.default_rng(seed).choice(len(ds), size=min(n_real, len(ds)), replace=False)
        loader = DataLoader(Subset(ds, idx.tolist()), batch_size=batch_size, num_workers=num_workers)
        feats, sharp = [], []
        for x in loader:
            x = x.to(self.device)
            feats.append(self._features(x))
            sharp.append(laplacian_sharpness(x))
        self.real_feats = torch.cat(feats)
        self.real_sharpness = torch.cat(sharp).mean().item()

    @torch.no_grad()
    def _features(self, x):
        return self.inception(to_uint8(x)).float().view(x.size(0), -1)

    @torch.no_grad()
    def fake_features(self, G, n, psi=1.0, seed=123):
        G.eval()
        g = torch.Generator().manual_seed(seed)
        feats, sharp = [], []
        for i in range(0, n, self.batch_size):
            z = torch.randn(min(self.batch_size, n - i), G.z_dim, generator=g).to(self.device)
            x = G(z, psi=psi)
            feats.append(self._features(x))
            sharp.append(laplacian_sharpness(x))
        return torch.cat(feats), torch.cat(sharp).mean().item()

    def evaluate(self, G, n_fake=10000, psi=1.0, seed=123, k=3):
        fake, sharpness = self.fake_features(G, n_fake, psi, seed)
        kid_mean, kid_std = kernel_inception_distance(self.real_feats, fake)
        precision, recall = precision_recall(self.real_feats, fake, k)
        return {
            "FID": frechet_distance(self.real_feats, fake),
            "KIDx1e3": kid_mean * 1e3,
            "KIDx1e3_std": kid_std * 1e3,
            "Precision": precision,
            "Recall": recall,
            "Sharpness": sharpness,
        }
