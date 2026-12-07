from .dcgan import DCDiscriminator, DCGenerator, dcgan_init
from .stylegan import StyleDiscriminator, StyleGenerator

# (generator channels per resolution 4..64, discriminator channels 64..4)
STYLEGAN_SIZES = {
    "stylegan": ((256, 256, 256, 128, 64), (64, 128, 256, 256, 256)),
    "stylegan_small": ((128, 128, 128, 64, 32), (32, 64, 128, 128, 128)),
}


def build_models(cfg):
    if cfg.model == "dcgan":
        if cfg.image_size != 64:
            raise ValueError("The DCGAN baseline is defined for 64x64 images only")
        G, D = DCGenerator(cfg.z_dim), DCDiscriminator()
        G.apply(dcgan_init)
        D.apply(dcgan_init)
    elif cfg.model in STYLEGAN_SIZES:
        g_ch, d_ch = STYLEGAN_SIZES[cfg.model]
        G = StyleGenerator(cfg.z_dim, cfg.z_dim, cfg.image_size, channels=g_ch)
        D = StyleDiscriminator(cfg.image_size, channels=d_ch)
    else:
        raise ValueError(f"unknown model {cfg.model!r}")
    return G, D
