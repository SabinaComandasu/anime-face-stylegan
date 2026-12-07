"""StyleGAN-inspired generator and discriminator (Karras et al., CVPR 2019).

Generator components taken from StyleGAN:
  * mapping network  z -> w (8 FC layers, pixel norm, 0.01 learning-rate multiplier)
  * learned constant 4x4 input instead of feeding z directly
  * AdaIN style modulation after each 3x3 convolution
  * per-pixel noise inputs with learned per-channel scale
  * style mixing regularisation (two latents, random crossover layer)
  * truncation trick in W space (w' = w_avg + psi * (w - w_avg))
  * equalised learning rate for all layers

Simplifications for 64x64 / Colab training: no progressive growing (trained
directly at 64x64, with skip-connected toRGB outputs as in StyleGAN2) and
bilinear upsampling instead of blurred upsampling.

Discriminator: residual blocks + minibatch standard-deviation layer.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SQRT2 = math.sqrt(2.0)


def lrelu(x):
    # Leaky ReLU with gain sqrt(2) to keep activations at unit variance
    # (needed with the equalised learning rate).
    return F.leaky_relu(x, 0.2) * SQRT2


class PixelNorm(nn.Module):
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-8)


class EqualLinear(nn.Module):
    def __init__(self, in_features, out_features, bias_init=0.0, lr_mul=1.0, activation=False):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) / lr_mul)
        self.bias = nn.Parameter(torch.full((out_features,), float(bias_init)))
        self.w_scale = lr_mul / math.sqrt(in_features)
        self.lr_mul = lr_mul
        self.activation = activation

    def forward(self, x):
        out = F.linear(x, self.weight * self.w_scale, self.bias * self.lr_mul)
        return lrelu(out) if self.activation else out


class EqualConv2d(nn.Module):
    def __init__(self, in_c, out_c, k, padding=0, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_c, in_c, k, k))
        self.bias = nn.Parameter(torch.zeros(out_c)) if bias else None
        self.w_scale = 1.0 / math.sqrt(in_c * k * k)
        self.padding = padding

    def forward(self, x):
        return F.conv2d(x, self.weight * self.w_scale, self.bias, padding=self.padding)


class MappingNetwork(nn.Module):
    def __init__(self, z_dim, w_dim, n_layers=8, lr_mul=0.01):
        super().__init__()
        layers = [PixelNorm()]
        for i in range(n_layers):
            layers.append(EqualLinear(z_dim if i == 0 else w_dim, w_dim, lr_mul=lr_mul, activation=True))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class NoiseInjection(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x, noise=None):
        if noise is None:
            noise = torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device, dtype=x.dtype)
        return x + self.weight * noise


class AdaIN(nn.Module):
    """Adaptive instance normalisation: y = gamma(w) * IN(x) + beta(w)."""

    def __init__(self, channels, w_dim):
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels)
        self.style = EqualLinear(w_dim, channels * 2)
        self.style.bias.data[:channels] = 1.0  # gamma starts at 1

    def forward(self, x, w):
        gamma, beta = self.style(w).chunk(2, dim=1)
        return gamma[:, :, None, None] * self.norm(x) + beta[:, :, None, None]


class StyleLayer(nn.Module):
    """[upsample] -> conv3x3 -> + noise -> lrelu -> AdaIN(w)."""

    def __init__(self, in_c, out_c, w_dim, resolution, upsample=False):
        super().__init__()
        self.upsample = upsample
        self.conv = EqualConv2d(in_c, out_c, 3, padding=1)
        self.noise = NoiseInjection(out_c)
        self.adain = AdaIN(out_c, w_dim)
        # fixed noise map, used for deterministic rendering (noise_mode="const")
        self.register_buffer("noise_const", torch.randn(1, 1, resolution, resolution))

    def forward(self, x, w, noise_mode="random"):
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.conv(x)
        if noise_mode == "random":
            noise = None
        elif noise_mode == "const":
            noise = self.noise_const.expand(x.size(0), -1, -1, -1)
        elif noise_mode == "none":
            noise = torch.zeros_like(x[:, :1])
        else:
            raise ValueError(noise_mode)
        x = self.noise(x, noise)
        return self.adain(lrelu(x), w)


class StyleGenerator(nn.Module):
    def __init__(self, z_dim=256, w_dim=256, resolution=64, channels=(256, 256, 256, 128, 64),
                 mapping_layers=8, mapping_lr_mul=0.01, w_avg_beta=0.995):
        super().__init__()
        n_blocks = int(math.log2(resolution)) - 1  # 4, 8, ..., resolution
        if len(channels) != n_blocks:
            raise ValueError(f"need {n_blocks} channel entries for resolution {resolution}")
        self.z_dim, self.w_dim, self.resolution = z_dim, w_dim, resolution
        self.w_avg_beta = w_avg_beta
        self.mapping_net = MappingNetwork(z_dim, w_dim, mapping_layers, mapping_lr_mul)
        self.const = nn.Parameter(torch.randn(1, channels[0], 4, 4))
        self.layers = nn.ModuleList()
        self.to_rgbs = nn.ModuleList()
        in_c = channels[0]
        for i, ch in enumerate(channels):
            res = 4 * 2 ** i
            self.layers.append(StyleLayer(in_c, ch, w_dim, res, upsample=i > 0))
            self.layers.append(StyleLayer(ch, ch, w_dim, res))
            self.to_rgbs.append(EqualConv2d(ch, 3, 1))
            in_c = ch
        self.num_ws = len(self.layers)  # one style vector per layer
        self.register_buffer("w_avg", torch.zeros(w_dim))

    def mapping(self, z, psi=1.0, truncation_cutoff=None, update_w_avg=False):
        """z [B, z_dim] -> ws [B, num_ws, w_dim] (optionally truncated)."""
        w = self.mapping_net(z)
        if update_w_avg:
            self.w_avg.copy_(self.w_avg_beta * self.w_avg + (1 - self.w_avg_beta) * w.detach().mean(0))
        ws = w.unsqueeze(1).repeat(1, self.num_ws, 1)
        if psi != 1.0:
            cutoff = self.num_ws if truncation_cutoff is None else truncation_cutoff
            trunc = self.w_avg + psi * (ws[:, :cutoff] - self.w_avg)
            ws = torch.cat([trunc, ws[:, cutoff:]], dim=1)
        return ws

    def synthesis(self, ws, noise_mode="random"):
        x = self.const.expand(ws.size(0), -1, -1, -1)
        rgb = None
        for i, to_rgb in enumerate(self.to_rgbs):
            x = self.layers[2 * i](x, ws[:, 2 * i], noise_mode)
            x = self.layers[2 * i + 1](x, ws[:, 2 * i + 1], noise_mode)
            y = to_rgb(x)
            rgb = y if rgb is None else F.interpolate(rgb, scale_factor=2, mode="bilinear", align_corners=False) + y
        return rgb

    def forward(self, z, psi=1.0, truncation_cutoff=None, noise_mode="random", mix_prob=0.0):
        ws = self.mapping(z, psi, truncation_cutoff, update_w_avg=self.training)
        if self.training and mix_prob > 0:
            ws2 = self.mapping(torch.randn_like(z))
            cutoff = int(torch.randint(1, self.num_ws, ()).item())
            mask = torch.rand(z.size(0), 1, 1, device=z.device) < mix_prob
            ws = torch.cat([ws[:, :cutoff], torch.where(mask, ws2[:, cutoff:], ws[:, cutoff:])], dim=1)
        return self.synthesis(ws, noise_mode)


class DBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = EqualConv2d(in_c, in_c, 3, padding=1)
        self.conv2 = EqualConv2d(in_c, out_c, 3, padding=1)
        self.skip = EqualConv2d(in_c, out_c, 1, bias=False)

    def forward(self, x):
        y = F.avg_pool2d(lrelu(self.conv2(lrelu(self.conv1(x)))), 2)
        s = self.skip(F.avg_pool2d(x, 2))
        return (y + s) / SQRT2


class MinibatchStdDev(nn.Module):
    """Appends the average feature std across a group of samples (Karras et al., 2018)."""

    def __init__(self, group_size=4):
        super().__init__()
        self.group_size = group_size

    def forward(self, x):
        b, c, h, w = x.shape
        g = min(self.group_size, b)
        if b % g:
            g = 1
        y = x.view(g, -1, c, h, w)
        y = (y - y.mean(0, keepdim=True)).pow(2).mean(0).add(1e-8).sqrt()  # [b/g, c, h, w]
        y = y.mean(dim=[1, 2, 3]).view(-1, 1, 1, 1).repeat(g, 1, h, w)
        return torch.cat([x, y], dim=1)


class StyleDiscriminator(nn.Module):
    def __init__(self, resolution=64, channels=(64, 128, 256, 256, 256), mbstd_group=4):
        super().__init__()
        n_blocks = int(math.log2(resolution)) - 2  # down to 4x4
        if len(channels) != n_blocks + 1:
            raise ValueError(f"need {n_blocks + 1} channel entries for resolution {resolution}")
        self.from_rgb = EqualConv2d(3, channels[0], 1)
        self.blocks = nn.Sequential(*[DBlock(channels[i], channels[i + 1]) for i in range(n_blocks)])
        self.mbstd = MinibatchStdDev(mbstd_group)
        c = channels[-1]
        self.final_conv = EqualConv2d(c + 1, c, 3, padding=1)
        self.fc = EqualLinear(c * 16, c, activation=True)
        self.out = EqualLinear(c, 1)

    def forward(self, x):
        x = self.blocks(lrelu(self.from_rgb(x)))
        x = lrelu(self.final_conv(self.mbstd(x)))
        return self.out(self.fc(x.flatten(1))).view(-1)  # logits
