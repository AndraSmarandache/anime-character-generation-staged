# 3. Reconstruction losses: why L1 alone gives blurry images

[← Landmarks](02-landmarks-and-heatmaps.md) · [Contents](README.md) · [Next: landmark-guided inpainting →](04-landmark-guided-inpainting.md)

## The task: inpainting

We cover a region of the image with a mask M and ask the network to fill it in. For a real portrait we know the correct answer, so we have a paired target and can compare pixel by pixel.

## The masked reconstruction loss

Context Encoders was one of the first networks trained exactly this way.

![Equation 1 of Context Encoders: masked L2](figures/pathak-eq1-masked-l2.png)

*Equation 1 from Deepak Pathak, Philipp Krähenbühl, Jeff Donahue, Trevor Darrell and Alexei A. Efros, "Context Encoders: Feature Learning by Inpainting", CVPR 2016. M̂ is the binary mask (1 where pixels are missing), F is the network and ⊙ is the element-wise product. The network receives the image with the hole, (1 − M̂) ⊙ x, and the error is measured only inside the hole.* [Paper, page 4](https://arxiv.org/pdf/1604.07379#page=4)

LaFIn uses the same idea with the L1 norm and divides by the mask size, so a small hole does not get less weight than a large one.

![Equation 2 of LaFIn: L1 normalised by the mask size](figures/yang-lafin-eq2-pixel.png)

*Equation 2 from Yang Yang, Xiaojie Guo, Jiayi Ma, Lin Ma and Haibin Ling, "LaFIn: Generative Landmark Guided Face Inpainting", 2019. N_m is the number of masked pixels.* [Paper, page 4](https://arxiv.org/pdf/1911.11394#page=4)

`masked_l1` in [scripts/run_anime_unet_heatmaps.py](../../scripts/run_anime_unet_heatmaps.py) is this formula: the sum of absolute differences inside the mask divided by 3 × the number of masked pixels.

## The problem: the average of every plausible answer

If several plausible eyes could sit under the mask, a network that minimises L2 or L1 learns a compromise between them, which is a smooth smudge.

![Context Encoders with L2 versus L2 plus an adversarial loss, Figure 1](figures/pathak-context-encoder-fig1.png)

*Figure 1 from Pathak and colleagues. (a) The input with the hole. (b) How a human artist fills it. (c) L2 alone: correct shapes, but blurred. (d) L2 plus an adversarial loss: sharper detail.* [Paper, page 1](https://arxiv.org/pdf/1604.07379#page=1)

The same effect appears in image-to-image translation.

![L1, cGAN and L1+cGAN on the same inputs, Figure 4 of pix2pix](figures/isola-l1-vs-cgan-fig4.png)

*Figure 4 from Isola and colleagues, CVPR 2017. The L1 column has the right structure but is blurred. cGAN alone is sharp but invents artefacts. L1 + cGAN combines the two.* [Paper, page 5](https://arxiv.org/pdf/1611.07004#page=5)

The pix2pix authors split the roles this way. L1 gets the **low frequencies** right (where the large shapes are) and the discriminator handles the **high frequencies** (lines and textures).

## The conditional adversarial loss

![Equation 1 of pix2pix: the cGAN objective](figures/isola-eq1-cgan.png)

![Equation 3 of pix2pix: the L1 term](figures/isola-eq3-l1.png)

![Equation 4 of pix2pix: the final objective](figures/isola-eq4-objective.png)

*Equations 1, 3 and 4 from pix2pix. D sees the pair (input x, image y) and tries to tell real images from generated ones. G tries to fool it while staying close to the target in L1. Their experiments use λ = 100.* [Paper, page 3](https://arxiv.org/pdf/1611.07004#page=3)

Context Encoders combines the two terms the same way, with weights λ_rec = 0.999 and λ_adv = 0.001.

![Equation 3 of Context Encoders: the joint loss](figures/pathak-eq3-joint-loss.png)

*Equation 3 from Pathak and colleagues.* [Paper, page 5](https://arxiv.org/pdf/1604.07379#page=5)

### PatchGAN: a discriminator that judges patches

pix2pix does not classify the whole image. It classifies each N×N patch as real or fake and averages the answers. A 70×70 patch on a 256×256 image gave the best trade-off in the paper. The discriminator then models local texture and linework rather than composition.

In v2 of our pilot, `PatchCritic` in [src/unet_heatmaps.py](../../src/unet_heatmaps.py) outputs a 16×16 map of scores. Each score sees a patch of roughly 26×26 px out of 64. We use a *hinge* loss and spectral normalisation, as in DeepFill v2 and LaFIn, and apply the loss only to patches that touch the filled region.

![The SN-PatchGAN hinge losses from DeepFill v2](figures/yu-deepfill-hinge-loss.png)

*The hinge objectives from Jiahui Yu and colleagues, "Free-Form Image Inpainting with Gated Convolution", ICCV 2019. The discriminator is pushed to score real patches above +1 and generated patches below −1; the generator raises the score of its own patches.* [Paper, page 5](https://arxiv.org/pdf/1806.03589#page=5)

## The perceptual loss

Instead of comparing pixels, we compare the features that a network pre-trained on ImageNet extracts.

![The transform network and the VGG-16 loss network, Figure 2 from Johnson and colleagues](figures/johnson-perceptual-fig2.png)

*Figure 2 from Justin Johnson, Alexandre Alahi and Li Fei-Fei, "Perceptual Losses for Real-Time Style Transfer and Super-Resolution", ECCV 2016. The loss network φ (VGG-16) stays fixed. The content loss ℓ_feat compares activations at relu3_3.* [Paper, page 4](https://arxiv.org/pdf/1603.08155#page=4)

![Reconstructions from features at different depths, Figure 3 from Johnson and colleagues](figures/johnson-feature-reconstruction-fig3.png)

*Figure 3 from the same paper: the image reconstructed from each layer's features. Early layers keep almost everything. Deep layers keep structure and content but not the exact colour and texture.* [Paper, page 6](https://arxiv.org/pdf/1603.08155#page=6)

![Equation 3 of LaFIn: a multi-layer perceptual loss](figures/yang-lafin-eq3-perceptual.png)

*Equation 3 from LaFIn: the L1 difference between the features of the filled image Î and the real image I, normalised by each map's size. They use relu1_1 to relu5_1 of VGG-19.* [Paper, page 4](https://arxiv.org/pdf/1911.11394#page=4)

Our loss network is SqueezeNet 1.1 (the first five blocks), the same one the training study already uses. Our images are only 64 px, and a small network is enough.

## What each pilot version uses

| | v1 | v2 |
| --- | --- | --- |
| Masked L1 (LaFIn eq. 2) | ✓ | ✓ |
| SqueezeNet perceptual loss | – | ✓, weight 0.5 |
| Hinge PatchGAN | – | ✓, weight 0.05 |
| Expectation | correct but blurred shapes | sharper lines, with a risk of artefacts |

Both arms (with heatmaps and the control without them) get exactly the same losses.

## Key points

- L1 or L2 on an uncertain target leads to the **average** of the answers, which is blur.
- A patch discriminator penalises local blur. A perceptual loss compares structure, not pixels.
- A *realistic* face needs all three. A *geometrically correct* face also needs the network to know where the eye goes, and that is what the heatmaps provide.

**Check yourself:** why does the ambiguity, and so the blur, fall when the network receives the upper-lid heatmap? What stays ambiguous (iris colour? the highlight?)?
