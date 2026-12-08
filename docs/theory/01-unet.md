# 1. U-Net: wide context and fine detail in one network

[← Contents](README.md) · [Next: landmarks and heatmaps →](02-landmarks-and-heatmaps.md)

## The problem it solves

An ordinary classification network compresses the image step by step. The resolution falls, the channel count rises, and the network ends with a vector that says *what* is in the image but not *where*. Segmentation, reconstruction and filling a missing region need both. The network must see the whole face (where the eyes are, how far the head is turned) and also place an eye corner to the exact pixel.

U-Net handles this with two symmetric paths joined by *skip connections*.

![The U-Net architecture from Figure 1 of the original paper](figures/ronneberger-unet-fig1.png)

*Figure 1 from Olaf Ronneberger, Philipp Fischer and Thomas Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015. Each blue box is a feature map. The channel count is written above it and the spatial size at its lower left. White boxes are copied feature maps from the contracting path. Cropped from the authors' diagram.* [Paper, page 2](https://arxiv.org/pdf/1505.04597#page=2)

## Reading the figure

1. **Contracting path (left, going down).** Two 3×3 convolutions with ReLU, then a 2×2 max pool (red arrow). Each step halves the resolution and doubles the channels: 64 → 128 → 256 → 512 → 1024.
2. **The bottom of the "U".** Each position here sees a large part of the image, so this level settles the overall layout.
3. **Expanding path (right, going up).** A 2×2 up-convolution (green arrow) doubles the resolution and halves the channels.
4. **Skip connections (grey arrows).** The map from the same level on the left is copied and *concatenated* with the upsampled map. The lower path supplies *what* and *roughly where*. The skip supplies *exactly where*.
5. **Output.** A 1×1 convolution (teal arrow) maps the channels to the classes or colours we want.

The original uses unpadded convolutions, so a 572×572 input gives a 388×388 output ("copy and crop"). Most modern implementations, including ours, pad the convolutions so input and output have the same size.

## Why the skips matter: the pix2pix evidence

Isola and colleagues compared the same network with and without skips.

![A plain encoder-decoder versus a U-Net with skips, Figure 3 of pix2pix](figures/isola-unet-skips-fig3.png)

*Figure 3 from Phillip Isola, Jun-Yan Zhu, Tinghui Zhou and Alexei A. Efros, "Image-to-Image Translation with Conditional Adversarial Networks", CVPR 2017. Left: an encoder-decoder in which all information passes through the bottleneck. Right: a U-Net in which mirrored layers are linked directly.* [Paper, page 3](https://arxiv.org/pdf/1611.07004#page=3)

![Encoder-decoder and U-Net results with L1 and L1+cGAN, Figure 5 of pix2pix](figures/isola-unet-l1-cgan-fig5.png)

*Figure 5 from the same paper. The top row is the encoder-decoder, the bottom row the U-Net. The columns use L1 alone and L1 with a conditional discriminator. Without skips, the result loses its structure even with the discriminator.* [Paper, page 6](https://arxiv.org/pdf/1611.07004#page=6)

## How this maps onto our code

| Original (2015) | `HeatmapUNet` in [src/unet_heatmaps.py](../../src/unet_heatmaps.py) |
| --- | --- |
| 572 px in, 388 px out, unpadded | 64 px in, 64 px out, padded |
| 5 levels, 64 to 1024 channels | 4 levels at 64, 32, 16 and 8 px with 32, 64, 128 and 192 channels |
| 2×2 max pool | 2×2 average pool |
| 2×2 up-convolution | nearest-neighbour upsampling then a 3×3 convolution, which avoids checkerboard patterns |
| no normalisation | GroupNorm and SiLU |
| input: the image | input: the masked image, the mask and 28 heatmap channels |

At 64 px an eye covers roughly 8 to 12 pixels. The 8×8 bottom level sees the whole face and can decide where the eye goes. The 64×64 skip keeps the exact end of a contour line. The training study already stated this hypothesis: the low-resolution path can see the entire face, while skips from finer layers retain the location of a small eye corner.

## Key points

- U-Net is an encoder plus a decoder with **concatenated skips** at every level.
- The skips do not add global understanding. They preserve **localisation**.
- A detail-preserving architecture does not by itself establish pose or symmetry. That needs explicit supervision, which the next chapter covers.

**Check yourself:** if you removed the 64×64 skip from our network, which would break first, the hair colour or the eyelid contour? Why?
