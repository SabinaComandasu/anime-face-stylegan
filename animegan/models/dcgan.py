"""DCGAN baseline (Radford et al., 2016), following the starting-point tutorial
"Generating Anime faces with GANs" (M. Bhatia, 2022): 64x64 output,
transposed-convolution generator, strided-convolution discriminator.
"""
import torch.nn as nn


def dcgan_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


class DCGenerator(nn.Module):
    def __init__(self, z_dim=128, ch=64):
        super().__init__()
        self.z_dim = z_dim

        def up(i, o):
            return [nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]

        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, ch * 8, 4, 1, 0, bias=False),  # 4x4
            nn.BatchNorm2d(ch * 8), nn.ReLU(True),
            *up(ch * 8, ch * 4),                                       # 8x8
            *up(ch * 4, ch * 2),                                       # 16x16
            *up(ch * 2, ch),                                           # 32x32
            nn.ConvTranspose2d(ch, 3, 4, 2, 1, bias=False),            # 64x64
            nn.Tanh(),
        )

    def forward(self, z, psi=1.0, **kwargs):
        # Truncation in Z space: scale the latent towards its mean (0).
        z = z * psi
        return self.net(z.view(z.size(0), -1, 1, 1))


class DCDiscriminator(nn.Module):
    def __init__(self, ch=64):
        super().__init__()

        def down(i, o):
            return [nn.Conv2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2, True)]

        self.net = nn.Sequential(
            nn.Conv2d(3, ch, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True),  # 32
            *down(ch, ch * 2),                                                # 16
            *down(ch * 2, ch * 4),                                            # 8
            *down(ch * 4, ch * 8),                                            # 4
            nn.Conv2d(ch * 8, 1, 4, 1, 0, bias=False),                        # 1
        )

    def forward(self, x):
        return self.net(x).view(-1)  # logits
