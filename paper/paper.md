# Style-Based Generation of Anime Character Faces: A Controlled Comparison with a DCGAN Baseline

**Sabina Comandasu**  
AIAC 1.1  
December 2026

## Abstract

We study unconditional generation of anime character faces at 64×64 pixels and compare a deep convolutional GAN (DCGAN) baseline with a generator inspired by StyleGAN. The style-based model combines a mapping network, a learned constant input, adaptive instance normalisation, per-pixel noise, style-mixing regularisation and an equalised learning rate, and is trained against a residual discriminator with a minibatch standard-deviation layer and lazy R1 regularisation. Four runs are trained under an identical data pipeline and training budget of 30 epochs, each differing from the previous one in a single factor: the architecture, the model capacity, and the addition of a perceptual feature-statistics loss. All models are evaluated on 10,000 samples with FID, KID, improved precision and recall, and a Laplacian sharpness measure. The style-based generator lowers FID from 50.25 to 37.41; a variant with half the channels and fewer parameters than the baseline still reaches 41.05, which indicates that the gain is due to the architecture rather than to model size. The perceptual loss further reduces FID to 28.00 and KID by 27%, but at the cost of recall. We also measure the truncation trick in the latent spaces of both models and show that truncation in the intermediate latent space *W* provides a monotone fidelity–diversity trade-off, whereas truncation in the input space of the DCGAN degrades both. All models were trained on free cloud GPUs, using per-epoch checkpoints that allowed training to be resumed on a different platform.

**Keywords:** generative adversarial networks, StyleGAN, anime face generation, truncation trick, perceptual loss, GAN evaluation

## 1  Introduction

Generative adversarial networks (GANs) [1] learn to synthesise images by training a generator against a discriminator that tries to separate real from generated samples. Anime character faces are a common benchmark for this setting: the domain has a consistent layout (large eyes, a centred face, stylised hair), clean outlines and flat colours, but also a wide range of hair colours, hairstyles and expressions that a generator has to cover [20].

This work starts from a DCGAN [2] baseline for anime faces [18, 19] and asks which design choices actually improve it under a small compute budget. We make three contributions:

(i) We implement a StyleGAN-inspired generator [4] adapted to 64×64 images and compare it with the DCGAN baseline in a controlled setting: four runs share the data pipeline, the resolution, the batch size, the number of epochs and the random seed, and each run differs from the previous one in a single factor.

(ii) We separate the effect of the architecture from the effect of model capacity by training a style-based generator with half the channels, which has fewer parameters than the baseline.

(iii) We evaluate two extensions, the truncation trick [4, 16] and a perceptual feature-statistics loss [11], with five complementary measures, and report their trade-offs between fidelity, diversity and sharpness.

The trained style-based generator is also used in an interactive application that exposes its latent controls (Section 6).

## 2  Related Work

**Convolutional GANs.** DCGAN [2] established a stable all-convolutional architecture with transposed convolutions, batch normalisation and strided-convolution discriminators. Progressive growing [3] enabled high-resolution synthesis and introduced the minibatch standard-deviation layer, which helps the discriminator detect a lack of variety in a batch of generated images.

**Style-based generators.** StyleGAN [4] maps the input latent *z* through a multilayer perceptron to an intermediate latent *w* and injects *w* into every layer of the synthesis network through adaptive instance normalisation (AdaIN) [6]. The synthesis network starts from a learned constant tensor and receives explicit per-pixel noise for stochastic detail. StyleGAN2 [5] replaced progressive growing with skip connections from each resolution to the output. Earlier work on anime characters [20] used a conditional DCGAN-style architecture with label information; in contrast, our setting is fully unconditional.

**Regularisation and losses.** The R1 gradient penalty [7] penalises the gradient of the discriminator on real data and is known to improve convergence. Perceptual losses [11] compare images in the feature space of a pretrained network such as VGG [12]; they are normally used with paired targets, which do not exist in unconditional generation.

**Evaluation.** The Fréchet Inception Distance (FID) [8] compares Gaussian fits of Inception-v3 [13] features of real and generated images. The Kernel Inception Distance (KID) [9] is an unbiased alternative that is better suited to small sample sizes. Improved precision and recall [10] separate fidelity (precision) from coverage of the real distribution (recall). Latent directions found by principal component analysis (GANSpace) [14] give interpretable controls without supervision.

## 3  Method

### 3.1  Baseline: DCGAN

The baseline follows the starting-point tutorial [18]. The generator maps *z* ∈ ℝ<sup>128</sup> to a 4×4×512 tensor with a transposed convolution and upsamples it four times with stride-2 transposed convolutions (512–256–128–64 channels), each followed by batch normalisation and ReLU, to a 64×64 RGB image with a `tanh` output. The discriminator mirrors this structure with stride-2 convolutions, batch normalisation and leaky ReLU. The generator has 3.81 M parameters and the discriminator 2.77 M.

### 3.2  Style-based generator

Figure 1 shows the generator. A mapping network *f* of eight fully connected layers, preceded by pixel normalisation and trained with a learning-rate multiplier of 0.01, maps *z* ∈ ℝ<sup>256</sup> to *w* = *f*(*z*) ∈ ℝ<sup>256</sup>. The synthesis network starts from a learned 4×4×256 constant and contains two style layers per resolution from 4×4 to 64×64 (channels 256, 256, 256, 128, 64), so that *w* is used by *L* = 10 layers. Each layer applies (optional bilinear upsampling,) a 3×3 convolution, additive Gaussian noise scaled by a learned per-channel factor, a leaky ReLU and AdaIN:

  AdaIN(*x*, *w*) = γ(*w*) ⊙ (*x* − μ(*x*)) / σ(*x*) + β(*w*),  (1)

where μ and σ are per-channel spatial statistics and γ, β are learned affine functions of *w*. Following StyleGAN2 [5], we do not use progressive growing; each resolution has a 1×1 output layer whose RGB output is upsampled and added to the next one. All layers use the equalised learning rate [3]. During training, with probability 0.9, a second latent is mapped and its *w* replaces the first one from a random layer onwards (style-mixing regularisation [4]). The generator has 5.62 M parameters, of which 0.53 M are in the mapping network.

![Generator architecture](figures/fig_architecture.svg)

**Figure 1:** The style-based generator used in this work. The mapping network *f* transforms *z* into *w*, which modulates every style layer through AdaIN (dashed lines). The synthesis network starts from a learned constant and adds the RGB output of each resolution to the upsampled output of the previous one. “A” marks the learned affine transform applied to *w* in each layer.

### 3.3  Discriminator and objective

The style-based discriminator converts the image to 64 channels with a 1×1 convolution and applies four residual blocks that halve the resolution down to 4×4 (channels 64, 128, 256, 256, 256). A minibatch standard-deviation layer [3] with groups of four appends the average feature standard deviation as an extra channel, followed by a 3×3 convolution and two fully connected layers that output a single logit (4.73 M parameters). Both networks are trained with the non-saturating logistic loss [1]:

  ℒ<sub>*D*</sub> = 𝔼<sub>*x*</sub>[softplus(−*D*(*x*))] + 𝔼<sub>*z*</sub>[softplus(*D*(*G*(*z*)))] + (γ/2) 𝔼<sub>*x*</sub>[‖∇<sub>*x*</sub>*D*(*x*)‖<sup>2</sup>],  (2)

  ℒ<sub>*G*</sub> = 𝔼<sub>*z*</sub>[softplus(−*D*(*G*(*z*)))] + λ<sub>P</sub> ℒ<sub>P</sub>,  (3)

where the last term of Eq. (2) is the R1 penalty [7] with γ = 1, applied every 16 steps and scaled by 16 (lazy regularisation [5]). The DCGAN baseline uses the same adversarial loss without R1. For evaluation and sampling we use an exponential moving average of the style-based generator weights with decay 0.999.

### 3.4  Perceptual feature-statistics loss

A standard perceptual loss [11] requires a target image for each generated image. In unconditional generation there is no such pair, so we match feature *statistics* instead. Let φ<sub>*l*</sub> denote the activations of an ImageNet-pretrained VGG16 [12] at layers relu1_2, relu2_2 and relu3_3. For a batch of real images *X* and generated images *Y* we compute, at every spatial location and channel, the batch mean μ<sub>*l*</sub> and the batch standard deviation σ<sub>*l*</sub>, and define

  ℒ<sub>P</sub> = ∑<sub>*l*</sub> ‖μ<sub>*l*</sub>(*Y*) − μ<sub>*l*</sub>(*X*)‖<sup>2</sup><sub>mean</sub> + ‖σ<sub>*l*</sub>(*Y*) − σ<sub>*l*</sub>(*X*)‖<sup>2</sup><sub>mean</sub>,  (4)

where ‖·‖<sup>2</sup><sub>mean</sub> is the mean squared difference. Because the faces in the dataset are roughly aligned, these per-location statistics describe where edges and textures (eyes, outlines, hair strands) are expected to appear. We hypothesised that this term would produce sharper details. It is used with λ<sub>P</sub> = 1 in the run `stylegan_perc`.

### 3.5  Truncation trick

For the style-based generator, truncation is applied in *W* [4]: *w*′ = *w̄* + ψ(*w* − *w̄*), where *w̄* is a running average of *w* updated during training (decay 0.995) and ψ ∈ [0, 1] controls how far samples are pulled towards the average face. The DCGAN has no intermediate latent space, so for comparison we scale the input latent, *z*′ = ψ*z*, which pulls it towards the mean of its prior [16].

## 4  Experimental Setup

### 4.1  Dataset

We use the Anime Face Dataset [17], which contains cropped anime faces at 64×64 pixels without labels. The download contains every image twice, in two folders, for a total of 43,102 files and 21,551 unique faces. Training uses the files as downloaded, so each face is seen twice per epoch (673 steps of 64 images); this choice is kept identical for all runs. The only augmentation is a random horizontal flip. For evaluation, duplicates are removed and 10,000 real images are drawn without replacement from the 21,551 unique faces. Figure 2 shows real examples.

<p align="center"><img src="figures/real_samples.png" width="320"></p>

**Figure 2:** Random real images from the Anime Face Dataset [17] at their native resolution of 64×64 pixels.

### 4.2  Runs and training details

Table 1 lists the four runs. Each run changes one factor with respect to the previous one, so that differences in the results can be attributed to that factor: the architecture (`dcgan` → `stylegan`), the capacity (`stylegan` → `stylegan_small`, half the channels in both networks) and the perceptual loss (`stylegan` → `stylegan_perc`). All runs use 64×64 images, a batch size of 64, 30 epochs (20,190 generator steps) and random seed 42. The optimiser is Adam [15]; its settings follow the respective original works and are listed in Table 1.

**Table 1:** Configuration of the four runs. The capacity change halves the channels of both networks. Parameter counts are for the generator (G) and the discriminator (D). The time is the measured training time for 30 epochs, without evaluation.

| Run | Changed factor | G / D params | *z* dim. | Adam lr, (β<sub>1</sub>, β<sub>2</sub>) | R1 γ | Mixing | EMA | λ<sub>P</sub> | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dcgan` | baseline | 3.81 M / 2.77 M | 128 | 2×10<sup>−4</sup>, (0.5, 0.999) | – | – | – | 0 | 25.9 min |
| `stylegan` | architecture | 5.62 M / 4.73 M | 256 | 2×10<sup>−3</sup>, (0.0, 0.99) | 1 | 0.9 | 0.999 | 0 | 194.0 min |
| `stylegan_small` | capacity | 2.05 M / 1.18 M | 256 | 2×10<sup>−3</sup>, (0.0, 0.99) | 1 | 0.9 | 0.999 | 0 | 81.3 min |
| `stylegan_perc` | perceptual loss | 5.62 M / 4.73 M | 256 | 2×10<sup>−3</sup>, (0.0, 0.99) | 1 | 0.9 | 0.999 | 1 | 213.5 min |

### 4.3  Evaluation protocol

For each model we generate 10,000 images at ψ = 1 (no truncation) with a fixed sampling seed and compare them with the 10,000 real images. All feature-based measures use the 2048-dimensional pool features of the FID-compatible Inception-v3 network [13]; images are resized to the network input. We report:

• **FID** [8], the Fréchet distance between Gaussian fits of real and generated features (lower is better);  
• **KID** [9], the unbiased squared maximum mean discrepancy with a cubic polynomial kernel, averaged over 100 random subsets of 1,000 images and reported as mean ± standard deviation ×10<sup>3</sup> (lower is better);  
• **Precision and recall** [10] with *k* = 3 nearest neighbours; precision is the fraction of generated samples that fall on the estimated real manifold (fidelity), recall is the fraction of real samples that fall on the estimated generated manifold (coverage);  
• **Sharpness**, the mean variance of the Laplacian of the grayscale image in [0, 1], a no-reference focus measure [21].

### 4.4  Compute and checkpointing

All runs were trained on free cloud GPUs: Google Colab (NVIDIA T4) and Kaggle notebooks. Neither platform provided enough free GPU time to finish the four runs in one session, since the runs took 8.6 GPU hours in total (Table 1). The training script therefore writes a full checkpoint (generator, discriminator, EMA generator, optimiser states and logs) after every epoch to persistent storage and resumes from the last checkpoint when restarted. The `dcgan` run finished on Colab; `stylegan` and `stylegan_small` were stopped on Colab after epochs 25 and 20, respectively, and resumed on Kaggle from those checkpoints; `stylegan_perc` was trained on Kaggle. Evaluation was performed on Kaggle with the final models. Because every value of the configuration is saved with each run, a resumed run continues with exactly the same settings.

## 5  Results

### 5.1  Comparison of the four runs

Table 2 reports the evaluation of the four runs and Figure 3 shows samples generated from the same latent vectors. The style-based generator improves on the baseline in every fidelity measure: FID decreases from 50.25 to 37.41 (−26%), KID from 53.3 to 33.4, and precision nearly doubles, from 0.248 to 0.478. Visually, the DCGAN samples contain more distorted faces and less consistent eyes, while the style-based samples have cleaner outlines and more symmetrical eyes.

**Table 2:** Evaluation of the four runs on 10,000 generated and 10,000 real images, without truncation (ψ = 1). ↓: lower is better; ↑: higher is better. The best value in each column is in bold.

| Run | G params | FID ↓ | KID ×10<sup>3</sup> ↓ | Precision ↑ | Recall ↑ | Sharpness |
| --- | --- | --- | --- | --- | --- | --- |
| `dcgan` | 3.81 M | 50.25 | 53.32 ± 1.30 | 0.248 | 0.054 | 0.111 |
| `stylegan` | 5.62 M | 37.41 | 33.40 ± 1.17 | 0.478 | **0.058** | 0.136 |
| `stylegan_small` | 2.05 M | 41.05 | 35.44 ± 0.94 | 0.408 | 0.020 | **0.137** |
| `stylegan_perc` | 5.62 M | **28.00** | **24.52 ± 0.80** | **0.522** | 0.040 | 0.120 |

| (a) `dcgan` | (b) `stylegan` | (c) `stylegan_small` | (d) `stylegan_perc` |
| :-: | :-: | :-: | :-: |
| ![Figure](figures/samples_comparison_0.png) | ![Figure](figures/samples_comparison_1.png) | ![Figure](figures/samples_comparison_2.png) | ![Figure](figures/samples_comparison_3.png) |

**Figure 3:** Uncurated samples of the four runs at ψ = 1 (FID 50.25, 37.41, 41.05 and 28.00, respectively). The latent vectors are the same for the three style-based runs; the DCGAN uses latents of its own dimension drawn with the same seed.

### 5.2  Architecture versus capacity

The run `stylegan_small` halves the channels of both networks, which reduces the generator to 2.05 M parameters, 46% fewer than the DCGAN generator. It still reaches an FID of 41.05 and a precision of 0.408, both clearly better than the baseline. The improvement of the style-based model is therefore not explained by its larger size; it comes from the architecture and training procedure. Capacity does matter for coverage, however: the recall of the small model (0.020) is the lowest of all runs, roughly a third of that of the full model.

### 5.3  Effect of the perceptual loss

Adding the feature-statistics loss gives the best FID (28.00, −25% with respect to `stylegan`), the best KID and the best precision. These gains come with two costs. First, recall decreases from 0.058 to 0.040, consistent with the loss pulling generated features towards the average statistics of the data. Second, contrary to our hypothesis, the Laplacian sharpness decreases from 0.136 to 0.120. Variance of the Laplacian increases with any high-frequency content, including artefacts, so a lower value does not necessarily mean lower visual quality; nevertheless, the data do not support the claim that the loss produces sharper images. The perceptual loss also adds about 10% to the training time (Table 1).

### 5.4  Training dynamics

Figure 4 shows samples of the style-based generator from fixed latent vectors during training. Face structure appears within the first eight epochs; later epochs mainly refine details and colours. Figure 5 shows the epoch-averaged losses. For the style-based runs, the gap between the mean discriminator outputs on real and generated images decreases steadily, from about 0.9 to about 0.35, which shows that the generator becomes harder to distinguish from the data as training proceeds. For the DCGAN the gap increases to about 0.9 and the discriminator loss fluctuates strongly, which indicates that its discriminator dominates the game. None of the runs shows a collapse of the losses or of the sample grids.

| (a) epoch 1 | (b) epoch 8 | (c) epoch 16 | (d) epoch 30 |
| :-: | :-: | :-: | :-: |
| ![Figure](figures/progress_stylegan_0.png) | ![Figure](figures/progress_stylegan_1.png) | ![Figure](figures/progress_stylegan_2.png) | ![Figure](figures/progress_stylegan_3.png) |

**Figure 4:** Samples of `stylegan` from the same 64 latent vectors after epochs 1, 8, 16 and 30.

![Figure](figures/fig_losses.png)

**Figure 5:** Epoch means of (a) the discriminator loss, (b) the adversarial part of the generator loss and (c) the difference between the mean discriminator outputs (after the sigmoid) on real and generated images. For `stylegan_small`, only the logs of epochs 21–30 were kept after the run was resumed on a different platform.

### 5.5  Truncation

Figure 6 and Table 3 report the effect of truncation, evaluated on 5,000 generated samples per value of ψ against the same 10,000 real images. For the style-based generator, truncation in *W* gives a monotone trade-off: as ψ decreases from 1.0 to 0.3, precision increases from 0.477 to 0.890 and recall decreases from 0.068 to almost zero. FID is lowest without truncation (38.29) and increases as ψ decreases, because FID penalises the loss of diversity. Figure 7 illustrates the visual effect: as ψ approaches 0, every sample converges to the same average face.

For the DCGAN, scaling *z* does not give a useful trade-off. Precision peaks at only 0.267 for ψ = 0.8 and falls to 0.000 at ψ = 0.3, where FID reaches 293.6. Scaling the input latent moves samples into a low-density region of the Gaussian prior that the generator rarely sees in training, whereas *w̄* is the average of the latents the style-based generator actually uses. This supports the observation of [4] that the intermediate latent space is better suited to truncation.

At ψ = 1 the sweep gives an FID of 38.29 for `stylegan`, compared with 37.41 in Table 2. The difference is expected: the sweep uses 5,000 instead of 10,000 generated images, and the FID estimator is biased upwards when fewer samples are used [9]. The trends within the sweep are unaffected, since all values of ψ use the same number of samples.

![Figure](figures/fig_truncation.png)

**Figure 6:** Effect of the truncation parameter ψ (5,000 samples per value) on (a) FID, logarithmic scale, (b) precision and (c) recall. For `stylegan`, truncation is applied in *W*; for `dcgan`, the input latent *z* is scaled.

**Table 3:** Truncation sweep, 5,000 generated samples per value of ψ. Because FID is biased upwards for smaller samples, these values are not directly comparable with Table 2.

| Model | ψ | 0.3 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `stylegan` | FID | 74.56 | 57.14 | 50.65 | 45.48 | 41.20 | 38.61 | 38.29 |
| `stylegan` | Precision | 0.890 | 0.840 | 0.773 | 0.725 | 0.640 | 0.562 | 0.477 |
| `stylegan` | Recall | 0.000 | 0.006 | 0.013 | 0.025 | 0.035 | 0.054 | 0.068 |
| `dcgan` | FID | 293.62 | 101.41 | 78.14 | 67.06 | 59.70 | 54.76 | 51.34 |
| `dcgan` | Precision | 0.000 | 0.097 | 0.205 | 0.259 | 0.267 | 0.266 | 0.248 |
| `dcgan` | Recall | 0.004 | 0.018 | 0.030 | 0.041 | 0.050 | 0.057 | 0.063 |

<p align="center"><img src="figures/truncation_grid.png" width="520"></p>

**Figure 7:** Truncation in *W* for `stylegan`. Each row uses one latent vector; the columns correspond to ψ = 0.0, 0.3, 0.5, 0.7, 0.9, 1.0 and 1.2. At ψ = 0 all rows show the average face *G*(*w̄*).

### 5.6  Style mixing

Because the generator receives one style vector per layer, the styles of two images can be combined by taking the vectors of some layers from a source image and the rest from a destination image. Figure 8 shows the result for three groups of layers. Copying the coarse styles (layers 1–4, resolutions 4×4 and 8×8) transfers the pose and the shape of the face and hair; the middle styles (layers 5–6, 16×16) transfer smaller facial features; the fine styles (layers 7–10, 32×32 and 64×64) mainly transfer the colour palette. This matches the hierarchy reported for photographs of human faces [4] and shows that the generator separates these factors without supervision.

![Figure](figures/style_mixing.png)

(a) coarse styles (layers 1–4)    (b) middle styles (layers 5–6)    (c) fine styles (layers 7–10)

**Figure 8:** Style mixing with `stylegan` (ψ = 0.8). In each panel, the top row shows the source images and the left column the destination images; every other image takes the styles of the indicated layers from the source in its column and all other styles from the destination in its row.

## 6  Application: Interactive Latent-Space Editing

To make the latent controls of the trained generator usable without code, we built a web application, *Chibi Studio*, on top of it. A user selects a face by its random seed and can (i) change ψ, (ii) mix the coarse, middle or fine styles of a second face, (iii) move the face along six directions in *W* and (iv) generate an animated interpolation between two faces. The directions are the leading principal components of 20,000 sampled *w* vectors, following GANSpace [14]; they were named by visual inspection (e.g., hair brightness, hair colour, head pose, face shape) and are not quantitatively validated. The application uses the checkpoint of `stylegan` after epoch 25, the last one that was retained locally; all quantitative results in Section 5 refer to the final models.

## 7  Limitations

The study has several limitations. (1) All images are 64×64 pixels, which limits the level of detail and requires the Inception features to be computed on strongly upsampled images. (2) Recall is below 0.07 for every model, so all generators cover only a small part of the real distribution; 30 epochs are short for a style-based GAN, and longer training is likely to increase coverage. (3) Each configuration was trained once with a single seed, so differences between runs of a few FID points may be within the variation between seeds; the only variance estimates we report are the KID standard deviations. (4) Training used the duplicated files of the dataset, which doubles the weight of every image but does not change the distribution. (5) The sharpness measure has no reference value for real images in our evaluation, so it can only be used to compare runs with each other. (6) Because of the platform changes, the training logs of the first 20 epochs of `stylegan_small` and the final weights of `stylegan` were not retained, which limits later reuse of these runs.

## 8  Conclusion

Under an identical data pipeline and training budget, a StyleGAN-inspired generator clearly outperforms a DCGAN baseline for 64×64 anime faces (FID 37.41 vs. 50.25), and a version with fewer parameters than the baseline still outperforms it (FID 41.05), which attributes the gain to the architecture. A perceptual feature-statistics loss further improves FID to 28.00 and precision to 0.522, but reduces recall and did not increase sharpness. Truncation in the intermediate latent space gives a controllable fidelity–diversity trade-off, while truncation of the input latent of the DCGAN does not. The style-based latent space also separates pose, facial features and colours, which makes it suitable for interactive editing. All results were obtained on free cloud GPUs by checkpointing after every epoch and resuming training across platforms. Future work should train at a higher resolution and for longer, repeat each run with several seeds, and retain every checkpoint.

## Acknowledgements

This work was carried out as project 6.4 of the course material *30 Practical Deep Learning Projects* by C. Bădică [19], whose examples provided the starting point (the DCGAN baseline and the dataset). Training used the free GPU tiers of Google Colab and Kaggle.

## References

1. I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, Y. Bengio. Generative adversarial nets. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2014.
2. A. Radford, L. Metz, S. Chintala. Unsupervised representation learning with deep convolutional generative adversarial networks. In *International Conference on Learning Representations (ICLR)*, 2016.
3. T. Karras, T. Aila, S. Laine, J. Lehtinen. Progressive growing of GANs for improved quality, stability, and variation. In *ICLR*, 2018.
4. T. Karras, S. Laine, T. Aila. A style-based generator architecture for generative adversarial networks. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019.
5. T. Karras, S. Laine, M. Aittala, J. Hellsten, J. Lehtinen, T. Aila. Analyzing and improving the image quality of StyleGAN. In *CVPR*, 2020.
6. X. Huang, S. Belongie. Arbitrary style transfer in real-time with adaptive instance normalization. In *IEEE International Conference on Computer Vision (ICCV)*, 2017.
7. L. Mescheder, A. Geiger, S. Nowozin. Which training methods for GANs do actually converge? In *International Conference on Machine Learning (ICML)*, 2018.
8. M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, S. Hochreiter. GANs trained by a two time-scale update rule converge to a local Nash equilibrium. In *NeurIPS*, 2017.
9. M. Bińkowski, D. J. Sutherland, M. Arbel, A. Gretton. Demystifying MMD GANs. In *ICLR*, 2018.
10. T. Kynkäänniemi, T. Karras, S. Laine, J. Lehtinen, T. Aila. Improved precision and recall metric for assessing generative models. In *NeurIPS*, 2019.
11. J. Johnson, A. Alahi, L. Fei-Fei. Perceptual losses for real-time style transfer and super-resolution. In *European Conference on Computer Vision (ECCV)*, 2016.
12. K. Simonyan, A. Zisserman. Very deep convolutional networks for large-scale image recognition. In *ICLR*, 2015.
13. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, Z. Wojna. Rethinking the Inception architecture for computer vision. In *CVPR*, 2016.
14. E. Härkönen, A. Hertzmann, J. Lehtinen, S. Paris. GANSpace: Discovering interpretable GAN controls. In *NeurIPS*, 2020.
15. D. P. Kingma, J. Ba. Adam: A method for stochastic optimization. In *ICLR*, 2015.
16. A. Brock, J. Donahue, K. Simonyan. Large scale GAN training for high fidelity natural image synthesis. In *ICLR*, 2019.
17. S. Rakshit. Anime Face Dataset. Kaggle, 2019.
18. M. Bhatia. Generating anime faces with GANs. *MLearning.ai*, 2022.
19. C. Bădică. *30 Practical Deep Learning Projects*, project 6.4: Anime character generation. Course material.
20. Y. Jin, J. Zhang, M. Li, Y. Tian, H. Zhu, Z. Fang. Towards the automatic anime characters creation with generative adversarial networks. arXiv:1708.05509, 2017.
21. J. L. Pech-Pacheco, G. Cristóbal, J. Chamorro-Martínez, J. Fernández-Valdivia. Diatom autofocusing in brightfield microscopy: A comparative study. In *International Conference on Pattern Recognition (ICPR)*, 2000.
