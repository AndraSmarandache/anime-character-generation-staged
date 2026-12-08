# 4. Landmark-guided inpainting

[← Reconstruction losses](03-reconstruction-losses.md) · [Contents](README.md) · [Next: experiment design →](05-experiment-design.md)

## LaFIn: the closest published work to our pilot

LaFIn completes faces with large missing regions with the help of landmarks.

![Three faces completed by LaFIn, with the predicted landmarks, Figure 1](figures/yang-lafin-fig1.png)

*Figure 1 from Yang Yang, Xiaojie Guo, Jiayi Ma, Lin Ma and Haibin Ling, "LaFIn: Generative Landmark Guided Face Inpainting", 2019. Left to right: the corrupted image, the predicted landmarks (green) over it, and the result.* [Paper, page 1](https://arxiv.org/pdf/1911.11394#page=1)

![The LaFIn architecture: the landmark predictor and the inpainting network, Figure 3](figures/yang-lafin-fig3.png)

*Figure 3 from LaFIn. Bottom: a lightweight module (MobileNet-V2) predicts 68 landmarks from the corrupted image. Top: the inpainting network receives the corrupted image **plus** the landmarks and produces the completed face, which a PatchGAN discriminator judges. During training, the ground-truth landmarks can replace the prediction.* [Paper, page 3](https://arxiv.org/pdf/1911.11394#page=3)

The authors argue that landmarks are a **sufficient, compact and easily edited** description of a face's topology (pose and expression). Edges and segmentation maps also carry this information, but they are harder to predict when half the face is missing.

![Visual comparison with other methods on CelebA, Figure 6](figures/yang-lafin-fig6.png)

*Figure 6 from LaFIn: (a) the original, (b) masked, (c)–(e) other methods, (f) LaFIn. Methods without guidance often produce distorted or blurred eyes and mouths in the masked region.* [Paper, page 7](https://arxiv.org/pdf/1911.11394#page=7)

## The key test: change the landmarks, does the face change?

![The same masked image completed with three different landmark sets, Figure 8](figures/yang-lafin-fig8.png)

*Figure 8 from LaFIn. (a) The real image. (b), (c), (d) The same masked image with three versions of the landmarks. (f), (g), (h) Results conditioned on (b), (c) and (d). (e) The result without landmark information.* [Paper, page 7](https://arxiv.org/pdf/1911.11394#page=7)

This figure contains both tests from our pilot:

- **(e) against (f)–(h)** is the **matched control**: the same network with no guidance.
- **(f), (g), (h)** are the **layout swaps**. If the result follows the requested landmarks and not just the surrounding context, the network really uses the spatial structure.

Our swap takes two forms:

1. *Swap*: the left-eye shape comes from another validation portrait, moved to the centre of the original eye.
2. *Wink*: the left-eye points are flattened towards their mean line, like a closed eye.

The external HRNet checks whether the drawn eye follows the requested shape.

## SPADE: how to bring a spatial map into a generator

For the next step, a generator that receives pose and geometry sampled from the real distribution, it matters *where* the heatmap enters the network.

![The SPADE block: the mask produces γ and β at every position, Figure 2](figures/park-spade-fig2.png)

*Figure 2 from Taesung Park, Ming-Yu Liu, Ting-Chun Wang and Jun-Yan Zhu, "Semantic Image Synthesis with Spatially-Adaptive Normalization", CVPR 2019. The input map passes through convolutions that produce a scale γ and a shift β **for every pixel**. These modulate the normalised activations.* [Paper, page 3](https://arxiv.org/pdf/1903.07291#page=3)

The authors show that when the semantic map enters only at the start of the network, normalisation layers tend to wash the information away. Re-introduced at every layer through γ and β, the map survives. The training study already tried weak spatial conditioning on a few synthesis layers. SPADE is the stronger version of the same idea.

## Key points

- LaFIn combines a landmark predictor, conditional inpainting, a PatchGAN and pixel, perceptual, style and TV losses.
- The evidence that a network uses landmarks is **editing them**, not just a lower error.
- SPADE shows how to inject a spatial map into every layer of a generator.

**Check yourself:** if the "swap" result is as close to the original shape as to the requested one, what does that tell you about what the network learned?
