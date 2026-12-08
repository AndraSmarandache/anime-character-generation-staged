# Theory for the 64 px anatomy pilot

Study notes for the 64 px anatomy pilot. The figures and equations are cropped from the original papers, with the source and page under each one. The explanations and the links to the project code are ours.

1. [U-Net: wide context and fine detail](01-unet.md) — Ronneberger 2015; the skip evidence from pix2pix
2. [Landmarks and heatmaps](02-landmarks-and-heatmaps.md) — the 28 anime points, Hourglass, HRNet
3. [Reconstruction losses](03-reconstruction-losses.md) — masked L1, blur, PatchGAN, perceptual loss
4. [Landmark-guided inpainting](04-landmark-guided-inpainting.md) — LaFIn, landmark editing, SPADE
5. [Experiment design](05-experiment-design.md) — matched control, swap, wink, what we measure, results
6.
7. [Diffusion models](07-diffusion-models.md) — why the GAN stalled, DDPM, EDM preconditioning and sampler, memorisation checks
8. [What photorealistic face models learn](08-face-generators-and-transfer.md) — multiscale drawing, camera geometry and FFHQ transfer

## Sources

| Paper | Chapters |
| --- | --- |
| Ronneberger, Fischer, Brox. [U-Net](https://arxiv.org/abs/1505.04597). MICCAI 2015 | 1 |
| Isola, Zhu, Zhou, Efros. [Image-to-Image Translation with Conditional Adversarial Networks](https://arxiv.org/abs/1611.07004). CVPR 2017 | 1, 3 |
| Newell, Yang, Deng. [Stacked Hourglass Networks](https://arxiv.org/abs/1603.06937). ECCV 2016 | 2 |
| Sun, Xiao, Liu, Wang. [Deep High-Resolution Representation Learning (HRNet)](https://arxiv.org/abs/1902.09212). CVPR 2019 | 2 |
| hysts. [anime-face-detector](https://github.com/hysts/anime-face-detector) (MIT) | 2 |
| Pathak et al. [Context Encoders](https://arxiv.org/abs/1604.07379). CVPR 2016 | 3 |
| Yu et al. [Free-Form Image Inpainting with Gated Convolution (DeepFill v2)](https://arxiv.org/abs/1806.03589). ICCV 2019 | 3, 6 |
| Cootes, Taylor, Cooper, Graham. [Active Shape Models](https://doi.org/10.1006/cviu.1995.1004). CVIU 1995 | 6 |
| Reinhard, Ashikhmin, Gooch, Shirley. [Color Transfer between Images](https://doi.org/10.1109/38.946629). IEEE CG&A 2001 | 6 |
| Johnson, Alahi, Fei-Fei. [Perceptual Losses](https://arxiv.org/abs/1603.08155). ECCV 2016 | 3 |
| Yang et al. [LaFIn](https://arxiv.org/abs/1911.11394). 2019 | 3, 4 |
| Park, Liu, Wang, Zhu. [SPADE](https://arxiv.org/abs/1903.07291). CVPR 2019 | 4 |
| Ho, Jain, Abbeel. [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239). NeurIPS 2020 | 7 |
| Karras, Aittala, Aila, Laine. [Elucidating the Design Space of Diffusion-Based Generative Models (EDM)](https://arxiv.org/abs/2206.00364). NeurIPS 2022 | 7 |
| Somepalli et al. [Diffusion Art or Digital Forgery?](https://arxiv.org/abs/2212.03860). CVPR 2023 | 7 |
| Carlini et al. [Extracting Training Data from Diffusion Models](https://arxiv.org/abs/2301.13188). USENIX Security 2023 | 7 |

The paper figures are used for study, with attribution. Check each paper's licence before publishing these notes.
