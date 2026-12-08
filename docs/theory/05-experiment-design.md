# 5. Experiment design: matched control, swap and wink

[← Landmark-guided inpainting](04-landmark-guided-inpainting.md) · [Contents](README.md) · [Next: repairing generated portraits →](06-repairing-generated-portraits.md)

## Why this pilot

The pose-balance pilot at 37k reduced major defects from 11 to 6 out of 24, but feature coverage fell from 0.381 to 0.236. The same small network (`LandmarkProbe`) supplied both the training signal and the geometry reading, so a generator could improve its own score without the drawn face improving.

The U-Net pilot asks a simpler, more direct question before any generator: **can a small network draw a plausible eye where we tell it to, using heatmaps?** On real portraits we know the right answer, so we can measure it.

## The arms

| | Control | Heatmap |
| --- | --- | --- |
| Architecture | `HeatmapUNet` | identical |
| Initial weights | seed 29 | identical |
| Batches and masks | same random generator | identical |
| Input | masked image + mask + **28 zero channels** | masked image + mask + **28 real heatmaps** |
| Losses | the same | the same |

The only difference is the information in the heatmap channels, so any difference in the results comes from there.

## Data

- The existing splits from `data/prepared/manifest.csv`, with disjoint groups of near-duplicate images.
- The same screening as the pose-balance pilot: only images with detector-confirmed landmarks, minus the 7 manually verified crops without a face. That leaves 13,473 training and 1,660 validation images.
- **The test split is not opened.**

## Training masks

Each image gets a region, then a rectangle around that region's landmarks with a random 2–5 px margin.

| Region | Points | Probability |
| --- | --- | --- |
| left eye | 11–16 | 30% |
| right eye | 17–22 | 30% |
| both eyes | 11–22 | 15% |
| mouth | 24–27 | 15% |
| nose and mouth | 23–27 | 10% |

## What we measure on validation

1. **Reconstruction:** masked L1 against the original for each region, plus the ratio between the *line energy* (mean luminance gradient) in the filled region and in the original. A ratio well below 1 means blur.
2. **Occluded eye:** we mask the left eye, the external HRNet finds the points on the result, and we measure the pixel distance to the annotations.
3. **Shape swap:** the left-eye shape comes from another portrait, moved to the centre of the original eye. We report how far the drawn eye is from the requested shape and from the original shape, and the share of portraits in which it is closer to the requested one.
4. **Wink:** the left eye in the heatmap is flattened to 15% of its opening. We report the opening HRNet measures and the share of portraits in which it falls below half of the original.
5. **Visual:** `examples.png`, where each column is a portrait and each row a condition.

## Interpretation

| Observation | Conclusion |
| --- | --- |
| Heatmap below control on the occluded eye | the heatmaps help localisation |
| In the swap, the result is closer to the requested shape | the network **uses** the layout, not just the context |
| In the wink, the opening falls only in the heatmap arm | the layout controls shape, not just position |
| Line-energy ratio ≈ 1 | the fill is as sharp as a real drawing |
| Control ≈ heatmap everywhere | the network ignores the channels and the test does not support the approach |

The experiment uses one seed. The landmark error depends on the detector that supplied the training annotations, and the eye spans only a few pixels at 64 px.

## Commands

```sh
# v1: masked L1 only
python -m scripts.run_anime_unet_heatmaps --out outputs/resolution64/study/unet-heatmap-pilot-seed29
# v2: adds a perceptual loss and a PatchGAN, identically in both arms
python -m scripts.run_anime_unet_heatmaps --out outputs/resolution64/study/unet-heatmap-v2-gan-seed29 \
  --perceptual .5 --adversarial .05
```

Results go to `outputs/` (ignored by git): `reconstruction.csv`, `detector.csv`, `examples.png` and the weights of both arms.

## Results

### v1: masked L1 only, seed 29, 6,000 updates per arm

Masked L1 (lower is better) and line-energy ratio (1 matches a real drawing) on 1,660 screened validation portraits:

| Mask | L1 control | L1 heatmap | Line energy control | Line energy heatmap |
| --- | ---: | ---: | ---: | ---: |
| Left eye | 0.222 | 0.202 | 0.61 | 0.66 |
| Right eye | 0.224 | 0.203 | 0.59 | 0.65 |
| Both eyes | 0.230 | 0.205 | 0.50 | 0.60 |
| Mouth | 0.073 | 0.063 | 0.36 | 0.58 |
| Nose and mouth | 0.064 | 0.056 | 0.29 | 0.53 |

A re-evaluation of the saved weights (`--reuse`) reproduced every L1 and detector value exactly.

External HRNet readings on the first 512 validation portraits, left eye. On the unmodified real portraits, HRNet lands 0.94 px from the annotations with a median opening of 0.80.

| Condition | Arm | Error to annotation (px) | Error to requested shape (px) | Median opening | Follows the request |
| --- | --- | ---: | ---: | ---: | ---: |
| Occluded eye | Control | 1.32 | — | 0.82 | — |
| Occluded eye | Heatmap | **1.03** | — | 0.80 | — |
| Shape swap (requested shape 2.15 px away) | Control | 1.39 | 2.27 | 0.84 | 7.8% closer to the swapped shape |
| Shape swap | Heatmap | 1.85 | **1.34** | 0.81 | **76.8%** closer to the swapped shape |
| Wink (requested opening 0.16) | Control | 1.30 | 3.02 | 0.81 | 0.8% below half the original opening |
| Wink | Heatmap | 3.37 | **1.59** | **0.08** | **96.1%** below half the original opening |

The heatmap arm uses the layout. It places the occluded eye within 0.1 px of the detector's own error on real portraits, follows a donor eye shape in three of four portraits and closes the eye on request in almost every case. The control keeps drawing the eye it infers from context.

![v1 fills on the first ten validation portraits](../research-figures/unet-heatmap-v1-examples.png)

*Rows from top: real portrait; left eye masked; control fill; heatmap fill; swap target (red points); swap, control; swap, heatmap; wink target; wink, control; wink, heatmap.*

In the visual sheet, the filled eyes are correctly placed but often soft, especially under dark hair and glasses. The geometry passes; the realism of the linework does not yet. That is the purpose of v2, which adds a perceptual loss and a PatchGAN to both arms.

### v2: adds SqueezeNet perceptual loss (0.5) and a hinge PatchGAN (0.05) to both arms

| Mask | L1 control | L1 heatmap | Line energy control | Line energy heatmap |
| --- | ---: | ---: | ---: | ---: |
| Left eye | 0.241 | 0.214 | 0.85 | 0.88 |
| Right eye | 0.241 | 0.214 | 0.84 | 0.88 |
| Both eyes | 0.286 | 0.246 | 1.04 | 1.05 |
| Mouth | 0.073 | 0.064 | 0.55 | 0.70 |
| Nose and mouth | 0.066 | 0.058 | 0.57 | 0.75 |

L1 rises slightly, as expected when the network stops averaging, while the line energy of filled eyes rises from about 0.65 to 0.88.

| Condition | Arm | Error to annotation (px) | Error to requested shape (px) | Median opening | Follows the request |
| --- | --- | ---: | ---: | ---: | ---: |
| Occluded eye | Control | 1.16 | — | 0.82 | — |
| Occluded eye | Heatmap | **0.95** | — | 0.80 | — |
| Shape swap | Control | 1.25 | 2.22 | 0.84 | 5.9% |
| Shape swap | Heatmap | 1.86 | **1.28** | 0.79 | **84.6%** |
| Wink | Control | 1.15 | 2.93 | 0.80 | 0.4% |
| Wink | Heatmap | 3.11 | **1.36** | **0.11** | **96.5%** |

The heatmap arm now places an occluded eye as precisely as HRNet reads real portraits (0.95 px against 0.94 px).

![v2 fills on the same ten validation portraits](../research-figures/unet-heatmap-v2-examples.png)

*The filled eyes show irises, highlights and lid lines in the v2 examples. The panel also shows a difficult eye behind glasses and a few iris colours that drift.*
