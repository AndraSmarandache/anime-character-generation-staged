# Anime Character Generation

**Deep Learning · Project 28**\
**Smarandache Andra-Maria · AIAC 1.B**\
[Faculty-formatted technical report](output/pdf/technical_report.pdf) · [Public project](https://github.com/AndraSmarandache/anime-character-generation-staged) · [Public executed notebook](https://github.com/AndraSmarandache/anime-character-generation-staged/blob/main/notebooks/project_walkthrough.ipynb) · [PowerPoint presentation](output/presentation/anime_character_generation_v4.pptx)

## 1. What I built

> Generate novel anime character faces.

I started with a small StyleGAN-inspired model at 32 × 32. I tested perceptual loss and built an explorer for seeds and truncation. Then I calibrated a structural loss on a native 64 × 64 GAN and compared a retrained GAN with EDM diffusion at the same training exposure. EDM covered more of the held-out feature space. The GAN drew in one pass and had lower measured eye deviation. [Classroom brief, §6.4](https://drive.google.com/file/d/1FYwhU2vkHqjklALxyEBYgZfQv_YJ7_P_/view)

![Six faces from the 28,000-update GAN used for contour calibration](report/figures/final-samples.png)

*Six faces from the contour-calibration GAN. The numbers identify the seeds.*

For the perceptual-loss experiment, both branches started at update 8,000 and ended at 10,000. The extra loss compared average SqueezeNet features from real and generated batches. On held-out data, the feature-distribution distance (MMD²) fell from **0.0746 to 0.0651**. Feature diversity fell slightly, from **0.283 to 0.278**. [Course training code](anime_faces/training/style_experiment.py)

![GAN-only and perceptual GAN outputs using the same seeds](report/figures/course-branches.png)

*GAN only above. GAN with perceptual loss below. Both rows use the same eight inputs.*

The explorer lets me change the seed or move its style toward the average. That second control is called truncation. At ψ = 0, all the displayed seeds use the same style. At ψ = 1, each keeps its own. [Truncation samples](report/figures/truncation.png) · [Explorer code](anime_faces/inference/explorer.py)

## 2. How I prepared the data

The archive had two identical folders. I kept one folder with **21,551 files**. Comparing fingerprints of the RGB pixels left **17,029 unique images**.

I used dHash to flag near-copies. It compares neighboring pixels in a 9 × 8 grayscale thumbnail and records 64 bits. I grouped images that differed by three bits or fewer. That gave **16,511 groups**, which stayed together when I split the data. [dHash example](report/figures/difference-hash.png) · [Split code](anime_faces/data/splits.py)

The final audit checked content, face position and visible face area. It used automated ratings, face detection and segmentation, plus 60 earlier manual exclusions. [Audit counts](report/evidence/dataset-counts.csv) · [Audit code](anime_faces/data/audit.py)

| Split | Unique images | Landmark-screened | Stricter portrait audit |
| --- | ---: | ---: | ---: |
| Training | 13,647 | 13,473 | 7,863 |
| Validation | 1,697 | 1,660 | 940 |
| Test | 1,685 | 1,653 | 964 |

The matched GAN and EDM used the same 13,473 landmark-screened training portraits. I used the stricter split for GAN calibration and drew 940 of its 964 approved test portraits for the fixed test reference. Both screens preserve the original split assignment. The stricter audit is a separate filter and keeps 28 training portraits outside the landmark-screened bank. [Anime Faces v1](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1) · [Evaluation protocol](output/edm-matched-gan/protocol.json)

## 3. Why I chose the native GAN

The generator starts with a small learned grid. A style vector changes the filters as the image grows. Demodulation controls the gain of those filters. The [saved feature maps](report/figures/synthesis-activations.png) show how the 32 × 32 model builds a portrait from that grid. [StyleGAN2](https://arxiv.org/abs/1912.04958) · [Generator code](anime_faces/models/stylegan.py)

At 64 × 64, I compared two GAN recipes for the same number of updates. I chose the demodulated GAN because it had lower FID and the detector found a single face more often. FID measures how close the generated and real image features are as distributions. [Comparison data](report/evidence/architecture-comparison.csv)

| Recipe at 6,000 updates | FID ↓ (288 draws) | One face detected (96 draws) |
| --- | ---: | ---: |
| Residual DCGAN | 309.63 | 28/96 |
| Compact demodulated GAN | 101.38 | 96/96 |

![Faces from DCGAN and the demodulated GAN after 6,000 updates](report/figures/gan-comparison.png)

*The two rows come from different training recipes. The result reflects the recipe as a whole.*

I also trained a small EDM model. A GAN draws a face in one pass. EDM starts with noise and refines the image over several steps. I evaluated the diffusion experiment separately. [Diffusion samples](report/figures/diffusion-sampling.jpg) · [EDM paper](https://arxiv.org/abs/2206.00364)

## 4. What I noticed about the eyes

Some portraits looked fine at first glance. When I zoomed in, one eyelid could look broken or smaller than the other. The discriminator assigned one score to the whole face. I wanted a way to check the eyes directly. [Eye crops and discriminator scores](report/figures/discriminator-examples.png)

I tested an eye-pair scorer on **512 held-out portraits**. In one test I changed contrast while keeping the pixel positions fixed. In another I warped the eyelids. I reused the same edited crops across pairings so the scorer had to judge how the eyes matched.

![Effects of crop standardization on the eye-pair scorer](report/figures/contrast-results.png)

*After normalization, the scorer ranked contrast-only changes at chance.*

- **Contrast only.** The ranking rate fell from **95.0% to 50.0%**.
- **Eyelid warp.** The ranking rate stayed near **93.6%**.
- **Local shadow.** The ranking rate rose from **49.4% to 73.3%**.

MRI intensity standardization gave me the idea. Image intensity can vary even when the structure stays in place. I used that idea to separate simple contrast changes from eye shape in anime portraits. [Eye diagnostic data](report/evidence/eye-transfer.csv) · [MRI intensity standardization](https://pubmed.ncbi.nlm.nih.gov/25379412/)

I then added a structural loss to the GAN. The frozen Before model drew a reference from the same synthesis inputs. A landmark probe estimated facial geometry, and ranges calibrated on real faces supplied pose-specific targets. I warped the reference locally around the adjusted landmarks. The generator learned from a masked Smooth L1 loss on normalized luminance and a half-weighted landmark projection loss. [Landmark overlay](report/figures/training-landmarks.png) · [Training objective](anime_faces/training/structure_objective.py)

| Model | Training |
| --- | --- |
| Before 024000 | Trained from scratch on 7,863 portraits |
| Control 028000 | Same Before checkpoint, 4,000 more updates with the usual GAN loss |
| After 028000 | Same Before checkpoint, 4,000 more updates with the structural term |

The selected structural weight was **1.9**. I chose it on the validation split. [Run selection](report/evidence/selection.json)

## 5. What changed

I evaluated two banks of 940 generated portraits per model. Both used the same real test reference. Coverage measures how much of the real feature space the samples reach. Feature-near pairs and dHash-near pairs measure two kinds of repetition.

| Bank | Model | FID ↓ | Coverage ↑ | Feature-near ↓ | dHash-near ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Primary | Before | 69.45 | 35.11% | 20.84% | 0.501% |
| Primary | Control | 69.82 | 34.47% | 17.16% | 0.499% |
| Primary | After | **67.06** | 34.36% | **16.56%** | 0.588% |
| Confirmation | Before | 68.97 | 35.74% | 20.82% | 0.520% |
| Confirmation | Control | 70.71 | 33.09% | 17.49% | 0.499% |
| Confirmation | After | **66.82** | 35.00% | **15.93%** | 0.559% |

After had lower FID and fewer feature-near pairs in both banks. Compared with Before, coverage fell slightly and coarse dHash matches increased. [Primary metrics](report/evidence/primary-quality.csv) · [Confirmation metrics](report/evidence/confirmation-quality.csv)

### The blind comparison

I compared portraits from the same seed. A/B order was shuffled and model names were hidden. The automated scorer used landmark confidence, geometry and local clarity. For two measurable faces, a score gap of 0.025 or less counted as a tie. A sole measurable side won. Two unmeasurable sides tied.

| Bank | Comparator | After wins | Comparator wins | Ties |
| --- | --- | ---: | ---: | ---: |
| Primary | Before | 47 | 61 | 52 |
| Confirmation | Before | 59 | 52 | 49 |
| Primary | Control | 68 | 46 | 46 |
| Confirmation | Control | 77 | 42 | 41 |

The two banks contained **320 Before–After pairs**. I reused those seeds to compare After with Control. After won more often against Control in both banks. The result against Before was mixed. [Primary blind data](report/evidence/primary-blind.json) · [Confirmation blind data](report/evidence/confirmation-blind.json)

![Eight Before and After pairs](report/figures/before-after-8.png)

*Six selected improvements and two limits. In seed 26121018, bangs cover the eye contour. Seeds 26121011 and 26121005 look more alike after training.* [All 32 fixed seeds](report/figures/before-after-32.png)

## 6. Matched GAN and EDM

I retrained the GAN on the landmark-screened bank of **13,473 portraits**, using **batch 64** for **37,500 updates with replacement**. The first 33,500 updates used adversarial training with ADA and R1. The last 4,000 added the contour objective at base weight 1.9. The EDM run used the same training bank, batch size and update count, or **2.4 million real image draws per model**. The models differ in objective, numeric precision, parameter count and compute per update.

The GAN maps a 64-dimensional Gaussian vector to a style and generates a portrait in one pass. EDM starts from an RGB noise canvas. Its preconditioned U-Net estimates a clean portrait at each noise level, and the 18-interval sampler uses 35 denoiser calls. [GAN training](anime_faces/training/gan.py) · [EDM model and sampler](anime_faces/models/edm.py) · [Frozen protocol](output/edm-matched-gan/protocol.json)

![Twenty-four recorded random portraits from each matched model](output/edm-matched-gan/sample-grid.png)

*Twenty-four recorded display draws per matched model. The distribution results use 940 draws per model against the same 940 held-out portraits.*

| Test metric | Matched GAN | EDM |
| --- | ---: | ---: |
| FID ↓ | 63.76 | 30.02 |
| KID ↓ | 0.03201 | 0.01108 |
| Coverage ↑ | 40.11% | 77.45% |
| Feature-near pairs ↓ | 11.51% | 5.04% |
| dHash-near pairs ↓ | 0.428% | 0.000% |

EDM had lower KID in all five blocks of 188 portraits per source. In the 160-portrait automated face audit, the GAN had lower median eye excess (0.00577 vs. 0.00863) and EDM had lower median overall geometry excess (0.02031 vs. 0.02189). Landmarks were measurable in 160 GAN portraits and 158 EDM portraits. [Distribution metrics](output/edm-matched-gan/metrics.csv) · [Face metrics](output/edm-matched-gan/face-metrics.csv)

## 7. What I learned

Overall geometry deviation fell by **0.00339** against Before (311 measurable pairs) and by **0.00431** against Control (310 pairs). Both 95% bootstrap intervals were below zero. Eye-width deviation fell against Before, while eye-opening deviation rose. [Paired results and intervals](report/evidence/paired-geometry.json)

The regularizer helped some parts of facial structure in the controlled GAN fork. It also came with a small drop in coverage against Before and more coarse near-matches. The matched EDM comparison gave stronger distribution results, while the GAN retained single-pass synthesis and the style controls. The reported blind outcomes are automated. Human preference and variation across independent training runs remain open questions.

My next experiment would compare a mask for hair-covered regions with a correction for local shadows. I would check whether either change helps the eye measurements while preserving coverage and variety.

[Code overview](README.md) · [Detailed project walkthrough](notebooks/project_walkthrough.ipynb)


## Reproduction settings

| Setting | 32 × 32 course GAN | Matched native GAN | Matched EDM |
| --- | --- | --- | --- |
| Training seed | 28 | 261216 | 31 |
| Batch | 32 | 64 | 64 |
| Updates | 8,000 + 2,000 | 33,500 + 4,000 | Checkpoint at 37,500 |
| Adam betas | (0, 0.99) | (0, 0.99) | (0.9, 0.999) |
| Learning rate | G 0.00030, D 0.00025 | G 0.00030, D 0.00025 | 0.0002 |
| EMA | Decay 0.99 | Half-life cap 10,000 draws | Half-life cap 250,000 draws |
| Regularization | Feature weight 0.1 | R1 0.1 every 16, ADA initial 0.2 | Dropout 0.1, warmup 1,000 |

The 28k calibration used batch 32, seed 261216 and shuffled epochs. Native continuations multiply both learning rates by 0.7. The contour objective uses weight 1.9, ramps over 1,000 updates and applies every second update. EDM uses noise log-mean −1.2, log-standard deviation 1.2 and sigma data 0.5. Sampling uses 18 solver intervals, rho 7, sigma max 80 and sigma min 0.002 before the final zero endpoint.

The public notebook includes the executed figures and tables. Exact training and evaluation require the screened arrays, cached annotation records and checkpoint or detector assets described in the README.

The archived-input matched evaluator reproduced the recorded metrics, protocol and display grid byte for byte on Apple MPS. [Reproduction guide](report/reproduction.md)
