"""GAN losses: non-saturating logistic loss (Goodfellow et al., 2014) and the
R1 gradient penalty (Mescheder et al., 2018).

For the DCGAN baseline the logistic loss is exactly the binary cross-entropy
used in the tutorial: BCE(D(x), 1) + BCE(D(G(z)), 0) for D and BCE(D(G(z)), 1) for G.
"""
import torch
import torch.nn.functional as F


def d_logistic_loss(real_logits, fake_logits):
    return F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()


def g_nonsaturating_loss(fake_logits):
    return F.softplus(-fake_logits).mean()


def r1_penalty(real_logits, real_images):
    (grad,) = torch.autograd.grad(real_logits.sum(), real_images, create_graph=True)
    return grad.pow(2).flatten(1).sum(1).mean()
