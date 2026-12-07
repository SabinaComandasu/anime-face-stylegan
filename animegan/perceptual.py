"""Perceptual (VGG feature-matching) loss for an unconditional generator.

A classic perceptual loss (Johnson et al., 2016) compares a generated image with
its paired target in the feature space of a pretrained VGG network. An
unconditional GAN has no paired target, so we match feature *statistics*
instead: for VGG16 layers relu1_2, relu2_2 and relu3_3 we match the per-location
batch mean and batch standard deviation of real and generated feature maps.
Because anime faces in the dataset are roughly aligned, the per-location
statistics encode where edges and textures (eyes, hair strands, outlines)
should appear, which pushes the generator towards sharper detail.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class VGGFeatureMatchingLoss(nn.Module):
    LAYERS = (3, 8, 15)  # relu1_2, relu2_2, relu3_3 in torchvision's vgg16.features

    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1)
        self.vgg = vgg.features[: max(self.LAYERS) + 1].eval()
        for p in self.vgg.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        return super().train(False)  # VGG always stays in eval mode

    def features(self, x):
        x = ((x + 1) / 2 - self.mean) / self.std
        feats = []
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.LAYERS:
                feats.append(x)
        return feats

    def forward(self, fake, real):
        with torch.no_grad():
            real_feats = self.features(real)
        loss = fake.new_zeros(())
        for f, r in zip(self.features(fake), real_feats):
            loss = loss + F.mse_loss(f.mean(0), r.mean(0)) + F.mse_loss(f.std(0), r.std(0))
        return loss
