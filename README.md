# Anime Character Generation with a StyleGAN-inspired GAN

Project 6.4 of *30 Practical Deep Learning Projects* (C. Bădică): generate new anime character faces.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SabinaComandasu/anime-face-stylegan/blob/main/notebooks/anime_face_generation.ipynb)

## What's in the project

| Component | Description |
|---|---|
| **Baseline** | DCGAN, following the starting-point tutorial [Generating Anime faces with GANs](https://medium.com/mlearning-ai/generating-anime-faces-with-gans-48679f2913e1) (M. Bhatia, 2022) |
| **Main model** | StyleGAN-inspired generator (Karras et al., CVPR 2019): mapping network, learned constant input, AdaIN, noise inputs, style mixing, equalised learning rate. Residual discriminator with minibatch-stddev, R1 penalty, generator EMA |
| **Model-size comparison** | `stylegan_small`, the same architecture with half the channels |
| **Extension 1: truncation trick** | w' = w̄ + ψ(w − w̄); FID / precision / recall measured over ψ, compared with z-truncation for DCGAN |
| **Extension 2: perceptual loss** | VGG16 feature-statistics matching loss added to the generator; effect on FID and sharpness |
| **Extension 3: latent-space UI** | Gradio app with controls for seed, ψ, style mixing and sliders along the PCA directions of W (GANSpace) |
| **Evaluation** | FID, KID, improved precision/recall, Laplacian sharpness, loss curves for diagnosing mode collapse |

## How to reproduce

1. Open the notebook in Colab using the badge above.
2. `Runtime > Change runtime type > T4 GPU`.
3. `Runtime > Run all`. The notebook clones this repo, installs the requirements, downloads the dataset with `kagglehub`, trains the four runs, evaluates them and saves all figures and tables to Google Drive (`MyDrive/anime-face-stylegan/results`).

Checkpoints are written after every epoch. If Colab disconnects, run the notebook again and each run resumes where it stopped. You can set `MAX_MINUTES` to split long runs across several sessions.

### Running locally

```bash
pip install -r requirements.txt
python -c "from animegan.data import download_dataset; print(download_dataset())"   # prints DATA_ROOT
python -m animegan.train --model dcgan    --run_name dcgan          --data_root DATA_ROOT
python -m animegan.train --model stylegan --run_name stylegan       --data_root DATA_ROOT
python -m animegan.train --model stylegan_small --run_name stylegan_small --data_root DATA_ROOT
python -m animegan.train --model stylegan --run_name stylegan_perc  --perceptual_weight 1.0 --data_root DATA_ROOT
```

Each value in `animegan/config.py` can be overridden with a `--name value` flag. The resolved configuration is saved in `runs/<run>/config.json`.

## Hyperparameters

| | DCGAN | StyleGAN / StyleGAN-small |
|---|---|---|
| Resolution, batch, epochs | 64×64, 64, 30 | 64×64, 64, 30 |
| Latent | z ∈ R^128 | z, w ∈ R^256, 8-layer mapping (lr × 0.01) |
| G channels (4→64 px) | 512-256-128-64 | 256-256-256-128-64 / 128-128-128-64-32 |
| Loss | non-saturating logistic (BCE) | non-saturating logistic + lazy R1 (γ = 1, every 16 steps) |
| Optimiser | Adam 2e-4, β = (0.5, 0.999) | Adam 2e-3, β = (0.0, 0.99) |
| Style mixing, EMA | – | p = 0.9, β = 0.999 |
| Augmentation | horizontal flip | horizontal flip |
| Seed | 42 | 42 |

## Repository layout

```
animegan/
  config.py        training configuration + per-model presets
  data.py          dataset download and loading
  models/dcgan.py  DCGAN baseline
  models/stylegan.py  StyleGAN-inspired generator and discriminator
  losses.py        logistic GAN loss, R1 penalty
  perceptual.py    VGG feature-matching perceptual loss
  train.py         training loop (CLI, checkpoints and resume, logging)
  metrics.py       FID, KID, precision/recall, sharpness
  viz.py           grids, loss curves, interpolation, truncation, style mixing
  explorer.py      Gradio latent-space explorer
notebooks/
  anime_face_generation.ipynb   end-to-end experiment notebook
```

## References

- T. Karras, S. Laine, T. Aila. *A Style-Based Generator Architecture for Generative Adversarial Networks.* CVPR 2019.
- T. Karras et al. *Analyzing and Improving the Image Quality of StyleGAN.* CVPR 2020.
- A. Radford, L. Metz, S. Chintala. *Unsupervised Representation Learning with Deep Convolutional GANs.* ICLR 2016.
- L. Mescheder, A. Geiger, S. Nowozin. *Which Training Methods for GANs do actually Converge?* ICML 2018.
- M. Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.* NeurIPS 2017.
- T. Kynkäänniemi et al. *Improved Precision and Recall Metric for Assessing Generative Models.* NeurIPS 2019.
- J. Johnson, A. Alahi, L. Fei-Fei. *Perceptual Losses for Real-Time Style Transfer and Super-Resolution.* ECCV 2016.
- E. Härkönen et al. *GANSpace: Discovering Interpretable GAN Controls.* NeurIPS 2020.
- S. Rakshit. *Anime Face Dataset.* Kaggle, 2019. https://www.kaggle.com/datasets/soumikrakshit/anime-face-dataset
- M. Bhatia. *Generating Anime faces with GANs.* 2022.
