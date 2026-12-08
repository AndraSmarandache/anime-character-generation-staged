# 6. Repairing generated portraits

[← Experiment design](05-experiment-design.md) · [Contents](README.md) · [Next: diffusion models →](07-diffusion-models.md)

## From real portraits to generated ones

The open problem in the project is different: the 36k demo generator draws faces whose eyes, mouths and cheeks are often malformed. This chapter uses the U-Net as a second stage after the generator. The demo checkpoint itself is only read and is never modified.

```text
z ~ N(0, I) ─► demo generator (36k, unchanged) ─► portrait
                                                    │
                                   external HRNet ◄─┘   28 landmarks + confidences
                                        │
                     PCA shape model ◄──┘   pull the points towards real face shapes
                                        │
             heatmap U-Net, one region at a time ─► repaired portrait
```

Image-generation tools often add a similar detect-and-refine stage for faces. Here every step can be checked: the shape model is fitted on training annotations only, the detector is independent of the U-Net, and the evaluation uses screened validation portraits.

## Step 1: a statistical shape model for landmarks

A malformed eye produces malformed landmarks. Refilling at those points would redraw the same mistake more sharply. Active shape models answer this with a statistical model of plausible shapes.

1. Centre each training shape (28 points) and divide by its RMS size, which removes position and scale.
2. Run PCA on the 56 coordinates and keep the components that explain 98% of the variance.
3. For a new shape, compute its coefficients, clip each to ±2.5 standard deviations of that component, and rebuild the shape.

Clipping the coefficients is the classic constraint from Cootes and colleagues, who limit each mode to about ±3√λ. A strongly unusual shape is drawn back to the nearest shape the training drawings support, while ordinary variation such as head turn and gaze passes unchanged. `ShapeModel` in [scripts/repair_anime_eyes.py](../../scripts/repair_anime_eyes.py) implements this. [Cootes, Taylor, Cooper and Graham, "Active Shape Models — Their Training and Application", CVIU 1995](https://doi.org/10.1006/cviu.1995.1004)

## Step 2: one region at a time

The first attempt masked both eyes together. The U-Net then had no visible eye from which to copy the iris colour, and it guessed: pink eyes turned blue, and some fills showed multicoloured speckles. Repairing the left eye first, with the right eye visible, and then the right eye, with the repaired left eye visible, removed both problems. It also matches the training distribution, where a single eye is masked in 60% of cases and both eyes in 15%.

## Step 3: free-form masks for blotches anywhere

DeepFill v2 trains with free-form masks so that a single network can fill holes of any shape.

![Free-form inpainting results, Figure 1 of DeepFill v2](figures/yu-deepfill-free-form-fig1.png)

*Figure 1 from Jiahui Yu, Zhe Lin, Jimei Yang, Xiaohui Shen, Xin Lu and Thomas Huang, "Free-Form Image Inpainting with Gated Convolution", ICCV 2019. Each triad shows the original image, the free-form input and the result. The masks follow no fixed shape; on the face, the mask and a sketch guide the edit.* [Paper, page 1](https://arxiv.org/pdf/1806.03589#page=1)

![Overview of DeepFill v2 with the SN-PatchGAN, Figure 3](figures/yu-deepfill-overview-fig3.png)

*Figure 3 from the same paper. The generator receives RGB, the mask and an optional sketch channel. The bottom row is the SN-PatchGAN: a fully convolutional, spectrally normalised discriminator whose every output neuron judges one patch.* [Paper, page 5](https://arxiv.org/pdf/1806.03589#page=5)

The same page notes that, for wide masks, U-Net skips carry almost no information into the centre of the hole, because the encoder sees zeros there. This is one reason the heatmaps matter: they are the only spatial signal inside a large mask.

Version 4 of the U-Net (`--mask-set face`) keeps the eye and mouth boxes and adds two mask types: a box over the inner face (cheeks, chin, eyes, nose and mouth) and two to four discs of 3–8 px radius placed near random landmarks.

## Results with the v2 U-Net

512 portraits from the demo at latent seed 90101, read by the external HRNet. "Strong asymmetry" means the log ratio of the two eye openings exceeds 0.5. Feature metrics use Inception features against 512 screened validation portraits.

| Group | Eye confidence | Median eye asymmetry | Strong asymmetry | Precision | Density | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real screened validation | 0.914 | 0.205 | 11.9% | — | — | — |
| Demo 36k | 0.894 | 0.279 | 14.5% | 0.670 | 0.708 | 0.418 |
| Both eyes in one pass | 0.917 | 0.219 | 9.2% | 0.576 | 0.677 | 0.426 |
| One eye at a time | 0.930 | 0.247 | 9.4% | 0.699 | 0.859 | 0.449 |
| One eye at a time, then the mouth | 0.930 | 0.247 | 9.4% | **0.713** | **0.868** | 0.445 |

MMD² stays at 0.033 to 0.034 in every row. Unlike the pose-balance loss, the repair does not reduce coverage.

This used the one-eye-at-a-time repair.

The eye masks reach the eye area. Dark cheek blotches and smudged mouths remain visible in the examples and motivate the free-form masks in step 3.

## Results with the v4 U-Net

v4 adds the inner-face box and free-form discs to the training masks and raises the PatchGAN weight to 0.15 for 10,000 updates. On validation it fills eyes with a line-energy ratio of 0.90, mouths with 0.76 and the inner face with 1.04, and keeps the 0.95 px occluded-eye error. Its weakness is the iris colour: with a stronger critic it sometimes invents a colour that does not match the other eye.

Same 512 generated portraits as above:

| Repair passes | Precision | Density | Coverage | MMD² | Strong asymmetry |
| --- | ---: | ---: | ---: | ---: | ---: |
| none (demo 36k) | 0.670 | 0.708 | 0.418 | 0.033 | 14.5% |
| left eye, right eye | 0.699 | 0.910 | 0.477 | 0.034 | 12.3% |
| left eye, right eye, mouth | **0.711** | **1.006** | **0.482** | 0.035 | 11.7% |
| inner face, left eye, right eye | 0.576 | 0.639 | 0.377 | 0.045 | 12.1% |
| face skin around the eyes, left eye, right eye | 0.658 | 0.698 | 0.326 | 0.051 | 13.5% |

Repainting the whole inner face removes dark blotches from cheeks, but with both eyes hidden the U-Net has no colour reference, so most eyes turn cyan and diversity falls. Keeping the eyes visible while repainting the skin preserves their colours, but every face gets flatter skin and MMD² rises to 0.051. Eyes and mouth, one region at a time, is the only combination that raises precision, density and coverage together.

**A blotch detector that did not work.** Reconstruction-based anomaly detection assumes that a network trained only on real drawings will repaint a defect very differently from the original. We repainted the face skin, smoothed the absolute difference and set the threshold at the 99.5th percentile of real skin pixels, on a calibration set of 512 real portraits disjoint from the evaluation set. It flagged 27% of calibration portraits, 26% of held-out real portraits and 24% of generated ones. On real drawings the U-Net repaints hair strands that cross the face and contour lines differently, so a large difference does not single out a defect. We do not use this pass. [Readings](../research-results/resolution64/study/eye-repair-v4-blotches-eyes-mouth/blotches.csv)

## Iris colour

The v4 example sheet shows a second realism problem: a refilled eye sometimes gets a different iris colour from the visible one. Three training changes did not fix it on validation. Feeding the left-right flipped masked image (v5, `--mirror`) puts the visible eye exactly where the hidden one was; an extra L1 loss on 4× pooled images (v6, `--lowpass 2`) targets low-frequency colour, following the pix2pix split of roles. Both kept the geometry (0.94 to 0.95 px) and sharpness (0.90 line energy) but left the iris-centre colour error at about 25 on the 0–255 scale, against 19.5 for v2 with its weaker critic. A 3 × 3 window at the iris centre also penalises a sharp highlight placed slightly differently, so this number overstates the visible mismatch.

The repair stage solves it directly with Reinhard colour transfer: after an eye is refilled, the a and b channels of its box in CIE Lab are shifted and scaled to match the other eye's box. Lightness, and with it the linework and highlights, stays as the U-Net drew it. `match_colour` in [src/unet_heatmaps.py](../../src/unet_heatmaps.py) implements this. [Reinhard, Ashikhmin, Gooch and Shirley, "Color Transfer between Images", IEEE CG&A 2001](https://doi.org/10.1109/38.946629)

To measure it on generated portraits, we compare the mean a, b colour of 5 × 5 windows at the two iris centres that HRNet finds. The same 512 portraits as before; the real reference set changed when the calibration set was added, so these feature values are not comparable with the earlier table.

| Group or repair (eyes, then mouth) | Median eye colour difference | Difference above 20 | Precision | Density | Coverage | MMD² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real screened validation | 4.7 | 5.1% | — | — | — | — |
| Demo 36k | 10.7 | 19.1% | 0.539 | 0.614 | 0.418 | 0.034 |
| v4 | 9.0 | 7.2% | 0.623 | 0.891 | 0.443 | 0.035 |
| **v4 with colour transfer** | **6.1** | **2.3%** | **0.631** | 0.879 | **0.451** | 0.037 |
| v6 | 10.0 | 8.0% | 0.613 | 0.769 | 0.430 | 0.038 |

The final repair uses the v4 U-Net, refills the left eye, the right eye and then the mouth, applies the colour transfer to each eye, and pulls only the landmarks it repaints towards the shape model. To avoid judging portraits already seen while tuning, it ran on a new set of 512 generated portraits (latent seed 90301).

| Fresh portraits (seed 90301) | Eye confidence | Strong asymmetry | Eye colour difference | Precision | Density | Coverage | MMD² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Real screened validation | 0.913 | 12.9% | 4.7 | — | — | — | — |
| Demo 36k | 0.897 | 11.7% | 9.9 | 0.635 | 0.752 | 0.412 | 0.032 |
| Repaired | **0.927** | **11.3%** | **5.9** | **0.684** | **1.040** | **0.461** | 0.033 |

![The first 24 fresh portraits from the demo (rows 1 and 3) and after the final repair (rows 2 and 4)](../research-figures/eye-repair-final-paired.png)

The paired samples show a grey blotch across a cheek that the eye and mouth passes leave visible. The table measures the change in iris colour and the feature distribution across the full draw.

## What is left

- **Blotches and smudged lower faces come from the generator.** Repainting the whole face removes them but flattens every face and lowers coverage; the reconstruction-difference detector could not tell them apart from real detail. Fixing them belongs in the generator.
- **Give the generator spatial evidence before it draws.** Sample a landmark layout from the shape model, inject its heatmaps through SPADE-style modulation (chapter 4) and compare the resulting portraits using the same HRNet and feature measurements.

## Commands

```sh
python -m scripts.repair_anime_eyes --unet outputs/resolution64/study/unet-heatmap-v2-gan-seed29/unet-heatmap.pt \
  --out outputs/resolution64/study/eye-repair-v2-two-pass
python -m scripts.repair_anime_eyes --unet outputs/resolution64/study/unet-heatmap-v2-gan-seed29/unet-heatmap.pt \
  --passes left_eye,right_eye,mouth --out outputs/resolution64/study/eye-repair-v2-eyes-mouth
# U-Net v4, v5 and v6
python -m scripts.run_anime_unet_heatmaps --out outputs/resolution64/study/unet-heatmap-v4-face-seed29 \
  --arms heatmap --mask-set face --steps 10000 --perceptual .5 --adversarial .15
python -m scripts.run_anime_unet_heatmaps --out outputs/resolution64/study/unet-heatmap-v5-mirror-seed29 \
  --arms heatmap --mask-set face --mirror --steps 10000 --perceptual .5 --adversarial .15
python -m scripts.run_anime_unet_heatmaps --out outputs/resolution64/study/unet-heatmap-v6-lowpass-seed29 \
  --arms heatmap --mask-set face --mirror --lowpass 2 --steps 10000 --perceptual .5 --adversarial .15
# final repair on fresh portraits
python -m scripts.repair_anime_eyes --unet outputs/resolution64/study/unet-heatmap-v4-face-seed29/unet-heatmap.pt \
  --passes left_eye,right_eye,mouth --match-colour --latent-seed 90301 \
  --out outputs/resolution64/study/final-repair-blind-90301
```
