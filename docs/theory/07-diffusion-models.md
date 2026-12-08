# 7. Diffusion models: a generator without a discriminator

[← Repairing generated portraits](06-repairing-generated-portraits.md) · [Contents](README.md)

## Why change the generator family

The repair in chapter 6 can redraw an eye or a mouth. It cannot fix the rest of the portrait: streaky hair, blotched cheeks, shapeless clothes and soft lines. Those come from the generator itself. The [64 px training study](../64px-training-study.md) tried dozens of changes to the compact GAN (R1, augmentation, demodulation, projected heads, close-pair losses, geometry inputs, a larger StyleGAN2).

Two facts from that study point at the training game rather than at one missing loss:

- **The discriminator is a moving, fallible judge.** It accepted visibly flawed portraits and missed that two eyes disagree (see the [two-eye test](../64px-training-study.md#does-the-judge-compare-the-two-eyes)). The generator only learns what the discriminator notices.
- **The generator repeats itself.** 816 pairs among 512 portraits were near duplicates, against 6 among 512 real portraits. Mode dropping is a known failure of adversarial training.

A diffusion model learns by **regression to a fixed target**. It sees a real image with a randomly sampled amount of Gaussian noise and tries to recover the clean image. There is no adversary. Sampling training images and noise levels gives rare faces a training signal, although limited model capacity and training can still hurt coverage.

## The idea in one figure

![A truck and a plane at increasing noise levels, and the output of an ideal denoiser at each level, Figure 1](figures/karras-edm-fig1-denoiser.png)

*Figure 1 from Tero Karras, Miika Aittala, Timo Aila and Samuli Laine, "Elucidating the Design Space of Diffusion-Based Generative Models" (EDM), NeurIPS 2022. (a) CIFAR-10 images with Gaussian noise of standard deviation σ. (b) The optimal denoiser D(x; σ) for each noisy image, computed analytically from the training set. At small σ it returns the image; at large σ it can only return a blur close to the dataset mean.* [Paper, page 2](https://arxiv.org/pdf/2206.00364#page=2)

Read panel (b) from right to left. A sampler starts from pure noise (σ = 80), asks the denoiser for its best guess, moves a little towards it, and repeats at a smaller σ. Coarse layout often becomes visible before finer marks such as eyelashes. Each prediction has access to the whole image. The order alone gives no guarantee that gaze, face angle and expression agree.

The denoiser is enough to sample, because it gives the score of the noisy distribution (EDM Eq. 3):

```text
∇ₓ log p(x; σ) = (D(x; σ) − x) / σ²
```

The ideal squared-error denoiser predicts the **conditional mean** of the clean image, given the current noisy image. Imagine a faint lash that could occupy one pixel on either side of a boundary. If the two possibilities are equally likely, averaging them puts half of the dark signal at each position. One prediction can therefore look soft while the feature remains uncertain. The sampler uses that prediction to take a step and then asks again at lower noise. More Heun steps give a finer approximation to the learned trajectory. The denoiser still supplies the same model of what an eye can look like. [EDM, §2 and Eq. 3](https://arxiv.org/pdf/2206.00364#page=2)

## The original formulation: DDPM

![The DDPM Markov chain from noise x_T to the image x_0, Figure 2](figures/ho-ddpm-fig2-graphical-model.png)

*Figure 2 from Jonathan Ho, Ajay Jain and Pieter Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS 2020. The forward process q adds noise step by step (dashed arrow); the learned reverse process p_θ removes it.* [Paper, page 2](https://arxiv.org/pdf/2006.11239#page=2)

![DDPM training and sampling algorithms](figures/ho-ddpm-alg1-alg2.png)

*Algorithms 1 and 2 from DDPM. Training picks a random step t, noises a real image in closed form and regresses the added noise ε. Sampling runs the chain backwards for T = 1000 steps.* [Paper, page 4](https://arxiv.org/pdf/2006.11239#page=4)

DDPM's network is a U-Net with group normalisation, self-attention at 16 × 16 and a sinusoidal embedding of t, the same family as the U-Net in [chapter 1](01-unet.md). It reached FID 3.17 on unconditional CIFAR-10. Its sampler needs 1000 network evaluations per image.

## EDM: the same model with the design choices separated

EDM rewrites DDPM, score-based models and DDIM in one notation and then picks each part on its own merits. Table 1 is the whole recipe; the right-hand column is what [src/diffusion.py](../../src/diffusion.py) implements.

![EDM Table 1: sampling, network preconditioning and training choices for four model families](figures/karras-edm-table1.png)

*Table 1 from EDM. Our code follows the "Ours (EDM)" column: σ(t) = t, the Heun solver with ρ = 7 time steps, the preconditioning c_skip, c_out, c_in, c_noise with σ_data = 0.5, log-normal training noise with P_mean = −1.2, P_std = 1.2, and the loss weight λ(σ).* [Paper, page 3](https://arxiv.org/pdf/2206.00364#page=3)

Three rows matter most for a small model:

- **Preconditioning.** The network F_θ never sees inputs or targets with a wild scale. `c_in` normalises the noisy input to unit variance. `c_skip` and `c_out` mix the noisy input and the network output, so at small σ the network only predicts a small correction and at large σ it predicts the image. The weight λ(σ) is chosen so that the effective weight λ(σ)·c_out(σ)² equals 1 at every noise level (EDM §5).
- **Training noise.** ln σ ~ N(−1.2, 1.2²) spends most updates at intermediate noise, where the loss can still be reduced. At very small σ the task is trivial; at very large σ it is hopeless.
- **Sampler.** The time steps are spaced so that steps get shorter near the data (ρ = 7), and Heun's second-order method corrects each Euler step.

![EDM Algorithm 1, deterministic sampling with Heun's second-order method](figures/karras-edm-alg1-heun.png)

*Algorithm 1 from EDM. With σ(t) = t and s(t) = 1, line 4 reduces to d = (x − D(x; t)) / t. Lines 6–8 evaluate the slope again at the end of the step and average the two slopes.* [Paper, page 5](https://arxiv.org/pdf/2206.00364#page=5)

![ODE solution trajectories in one dimension for three schedules, Figure 3](figures/karras-edm-fig3-ode-curvature.png)

*Figure 3 from EDM: a toy dataset with two points at x = ±1. With σ(t) = t (panel c) the trajectories are close to straight lines at large σ, so a few long steps lose little accuracy. This is why 18 Heun steps (35 network evaluations) were enough for CIFAR-10.* [Paper, page 6](https://arxiv.org/pdf/2206.00364#page=6)

With these choices EDM reached FID 1.79 (class-conditional) and 1.97 (unconditional) on CIFAR-10 with 35 network evaluations per image.

## Our model

| Part | Choice | Code |
| --- | --- | --- |
| Data | Screened 64 px train split, 13,473 portraits, random horizontal flips | [scripts/train_anime_diffusion.py](../../scripts/train_anime_diffusion.py) |
| Network | U-Net at 64, 32, 16 and 8 px with widths 64, 128, 128, 128; two residual blocks per level on the way down and three on the way up; self-attention at 16 and 8 px and in the middle; adaptive group normalisation from the noise embedding; dropout 0.1; 9.9 M parameters | [src/diffusion.py](../../src/diffusion.py) |
| Preconditioning and loss | EDM Table 1, σ_data = 0.5 | `Denoiser`, `edm_loss` |
| Optimiser | Adam, learning rate 2·10⁻⁴ after a 1,000-step warm-up, batch 64, gradient clipping at 1, bfloat16 autocast | |
| Weight average | EMA with a half-life of 250k training images, ramped up as 5% of the images seen (the EDM training loop) | |
| Sampler | EDM Heun, ρ = 7, σ from 80 to 0.002, deterministic | `sample` |

On the M5 GPU one update of 64 portraits takes about 1.3 s, so 40,000 updates (2.56 M training images) take about 14.5 hours. The demo GAN saw 1.15 M images in its 36,000 updates of 32.

## Memorisation: the risk that comes with a small dataset

A denoiser that is too good on 13,473 training images could learn to return the training images themselves. Somepalli et al. found more replication when diffusion models are trained on smaller datasets, and Carlini et al. extracted near-copies of training images from several diffusion models, including small CIFAR-10 models, at a higher rate than from GANs trained on the same data. So every evaluation here includes:

- exact RGB matches and difference-hash matches against the full train split (the screen used throughout the training study);
- the pixel distance from each generated portrait to its nearest training portrait, compared with the same distance for real validation portraits, which the model never saw;
- a sheet with the generated portraits that lie closest to the training set next to their nearest training neighbours.

## How we compare it with the GAN

The real reference, the demo portraits and the repaired portraits are the same 512 + 512 + 512 images as in the final repair review of chapter 6 (latent seed 90301). [scripts/evaluate_anime_diffusion.py](../../scripts/evaluate_anime_diffusion.py)

## When two denoisers disagree

Let `D₁` be the denoiser from a later checkpoint and `D₀` the denoiser from an earlier checkpoint. Both read the same noisy image `x` at the same noise level `σ`. Their difference can be used as a correction to `D₁`.

```text
Dguided(x, σ) = D₁(x, σ) + (w − 1) × [D₁(x, σ) − D₀(x, σ)]
```

At `w = 1`, the correction is zero. If the current model predicts `0.60` for a pixel and the earlier model predicts `0.40`, then `w = 1.5` gives `0.70` at that denoising call. The image emerges through repeated calls. An edge can get clearer even when both models place it in the wrong spot. Karras et al. studied this as autoguidance, including when the main model is unconditional. [Autoguidance, §4](https://arxiv.org/html/2406.02507v3#S4)

![Samples from the authors' toy two-dimensional distribution after autoguidance](https://arxiv.org/html/2406.02507v3/figures/toy2d/ours.jpg)

*Authors' Figure 1(e). The dots are generated samples, and the outline encloses the high-probability part of the toy distribution. The examples explore how hard it is to stay near that outline while still visiting its different branches.* [Full figure and unguided panel](https://arxiv.org/html/2406.02507v3#S3.F1)

![Real validation portraits, 36k GAN, GAN with repair and diffusion at 7,500 updates](figures/diffusion-7500-comparison.png)

*Project examples. The bottom row is from the unconditional diffusion model at 7,500 updates, with 64 training images per update and 18 deterministic Heun steps at sampling. The first row shows screened validation drawings. The GAN and repair rows are paired. Diffusion uses a different latent representation, so correspondence across those rows is by column for display only.*

The bottom row has finer hair strokes than the GAN rows. Look at the mouth in column 5 and the eyes in columns 2 and 10. Sharpness does not resolve whether an iris is well placed or a mouth reads as one continuous shape. The 7,500-update denoiser has seen 480,000 images including repeats. The 36,000-update GAN saw 1,152,000. At batch size 64, **18,000 diffusion updates** match the GAN's exposure count. That comparison still has different training costs.

### Does extra contrast fix the eyes?

![Ten starting noises drawn at four guidance weights with the same denoiser](figures/diffusion-7500-autoguidance.png)

*Project result. The 7,500-update EMA uses the 2,500-update EMA as its guide. Rows reuse the same starting noise and 18 solver steps. Column 2 gains contrast without resolving the eye mismatch. The darker contours in the last row can make the same defect easier to see.*

For 64 noise draws, we flagged a chroma gap above 20. We also required valid face geometry, each eye's mean landmark confidence of at least 0.5, each eye's aperture ratio of at least 0.15 and an absolute image-space pose proxy of at most 0.2. This creates a subset of readable and approximately frontal eye pairs. We report how many portraits pass the gate because a different generator or a different edit can change detector confidence and eligibility.

| Variant | Above 20, all 64 | Above 20, eligible only |
| --- | ---: | ---: |
| Real validation | 3 | 1 / 51 |
| No guidance | 41 | 38 / 57 |
| Guidance `w = 1.5` | 44 | 40 / 56 |
| Guidance `w = 2` | 44 | 40 / 56 |
| Guidance `w = 2.5` | 42 | 35 / 54 |
| No guidance, followed by iris colour editing | 8 | 8 / 57 |

At `w = 2.5`, seven of the 54 eligible pairs fell to 20 or below, and six crossed the same threshold in the other direction. The early guide does little for this diagnostic. Iris colour editing produces a larger change, which is expected because the edit targets chroma. Contour repair needs a separate pass. We keep the raw outputs as the primary result. [Chroma readings](../research-results/resolution64/study/diffusion-7500-guidance/eye-summary.csv) · [Paired changes](../research-results/resolution64/study/diffusion-7500-guidance/paired-eye-readings.csv) · [Audit script](../../scripts/audit_anime_diffusion_eyes.py)

## Read the eyes in context

The chroma diagnostic averages the CIE Lab `a` and `b` channels in a small window around each estimated eye centre. For vectors `cₗ` and `cᵣ`, its value is `Δ = ‖cₗ − cᵣ‖₂`. For example, if the readings are `(8, −2)` and `(20, 14)`, the gap is `√(12² + 16²) = 20`. A fringe, a highlight or a wrong landmark can change that reading. Report the fraction of images on which the probe can read both eyes and inspect visible eyes by hand. Two well-drawn irises with different colours can be an intentional design choice.

For the visual check, judge agreement in the direction of the pupils only when both eyes are visible. For a turned head, assess foreshortening with the cheek and nose placement. For a wink, follow the closed lid and check whether it reads as a single stroke. [Anime Face Detector landmark layout](https://github.com/hysts/anime-face-detector#anime-face-detector)

On the same screened training annotations, a strict dataset proxy passes 43.7% of images while the broader diffusion geometry thresholds pass 80.8%. This comparison uses landmark positions. The generated-portrait audit additionally checks landmark confidence. Report the rule when comparing proportions. [Threshold comparison](../64px-training-study.md#keep-faces-in-the-experiment)

## Can we tell the source?

![Forty-eight shuffled portraits with no source labels displayed](figures/diffusion-7500-blind.png)

The panel contains 24 screened validation drawings and 24 7,500-update diffusion samples from fresh noise. The sampler uses 18 steps and no guidance. The appearance ratings were **6 clear, 13 uncertain and 5 with major defects** for diffusion, compared with **21 clear, 3 uncertain and 0 with major defects** for real drawings. The groups share the same display scale and were shuffled with seed `90380`.

Try tiles 17 and 25. Tile 17 uses two iris colours but the eyes read as part of the same face. In tile 25, the nose and lower lip break into dark marks. Both came from diffusion. The contrast shows what the colour-gap diagnostic cannot decide.

### How much of the validation set does it cover?

In a larger set of 512 samples per pipeline, feature coverage rose to `0.781` for diffusion. Coverage counts the share of real validation features with a generated neighbour in the corresponding local neighbourhood. Precision asks the reverse question from the generated side.

| Pipeline | MMD² ↓ | Feature precision ↑ | Feature coverage ↑ |
| --- | ---: | ---: | ---: |
| 36k GAN | 0.0319 | 0.635 | 0.412 |
| 36k GAN with repair | 0.0328 | 0.684 | 0.461 |
| 7.5k diffusion | 0.0233 | 0.783 | 0.781 |

All three rows use the same 512 screened validation drawings. The MMD² figure is based on Inception embeddings. Eyes and mouths occupy a small part of each image. Visual review remains necessary when a failure affects a few pixels. [Feature measurements](../research-results/resolution64/study/diffusion-7500-eval/feature-metrics.csv)

The raw diffusion group had **0** close difference-hash pairs, compared with **701** for the GAN and **7** for real validation. Inception still flagged **14,368** close diffusion pairs at the validation 1st-percentile cutoff, compared with **1,309** for real validation. The two measurements see different kinds of repetition. Small pixel arrangements vary more while many drawings still share broader features. None of the 512 diffusion portraits matched the training set by exact RGB or by the close-hash screen. [Repetition counts](../research-results/resolution64/study/diffusion-7500-eval/repetition.csv) · [Training-neighbour check](../research-results/resolution64/study/diffusion-7500-eval/training-neighbour-summary.csv)

The first test uses an inexpensive same-noise comparison before introducing landmarks to the denoiser. Measuring gaze would need pupil or iris points. Our 28-point probe gives eyelid contours, so it supplies a proxy for aperture and chroma windows. The review records apparent gaze visually. If these defects persist at later checkpoints, a spatial control experiment can compare a zero-initialised landmark input against a matched continuation, using the same noise and swapping layouts. ControlNet illustrates this type of connection. [ControlNet](https://arxiv.org/abs/2302.05543)

## Can the repair follow a different generator?

![Paired portraits showing raw diffusion samples in rows 1 and 3, and the same samples after eye and mouth repair in rows 2 and 4](figures/diffusion-7500-repair.png)

The same U-Net used on the GAN sees a masked version of each diffusion portrait and the proposed landmark heatmaps. It fills one eye at a time, then fills the mouth. In the first row, the second portrait has two differently shaped eyes and a fragmented mouth. The second row keeps the angle and hair while putting both eyes on more coherent contours. Other examples lose some of the variation in iris colour or get a simpler mouth. The raw diffusion checkpoint and the repair network stay frozen for this test. [How the repair works](06-repairing-generated-portraits.md)

We used 96 previously unreviewed diffusion draws. A new shuffled panel used 24 separate draws per condition.

| Group | Chroma gap above 20 in 96 | Feature coverage in 96 |
| --- | ---: | ---: |
| Real screened validation | 4 | Reference |
| Raw diffusion | 60 | 0.8125 |
| Diffusion with eye and mouth repair | 6 | 0.7708 |

This is the strongest clarity result so far. The repair reduces coverage and changes some expressions.

### Would we mistake a repaired portrait for a real drawing?

![Shuffled panel of 32 repaired diffusion outputs and 32 real validation drawings](figures/diffusion-7500-repair-source-screen.png)

We repeated the repair on 128 additional noise draws, all distinct from those used in the earlier diffusion and repair panels. The share with an eye-window chroma gap above 20 went from **81/128 to 10/128**. Coverage went from `0.898` to `0.844` on the new reference set. There were no exact RGB matches or close difference-hash matches to training in the 128 repaired portraits. The closest repaired portrait by pixel RMS was 47.19 away on a 0–255 scale. The closest validation drawing was 26.72 away. Pixel and hash checks can miss more distant visual copies.

Excluding that tile leaves **56/63**. The next comparison keeps the same noise input and changes the sampler's step count, to test how much of that is due to numerical resolution during sampling.

## What changes by 10,000 updates?

![Eight paired outputs from the 7,500- and 10,000-update checkpoints](figures/diffusion-7500-10000.png)

Both rows use the same initial noises, 18 solver steps and no repair. At 10,000 updates the model has seen 640,000 training images including repeats. On the full set of 64 paired draws, the number of eye-window chroma gaps above 20 fell from **41 to 30**. Of the 56 images that passed the eye and pose eligibility checks at both checkpoints, 14 crossed below or onto the threshold and one crossed in the other direction. The portraits in columns 2 and 3 show more similar eye colours. Column 8 still has uneven eye colour and contours. This is one fixed-noise trend, before a larger independent visual review. [Checkpoint eye readings](../research-results/resolution64/study/diffusion-10000-trend/eye-summary.csv) · [Paired changes](../research-results/resolution64/study/diffusion-10000-trend/paired-eye-readings.csv)

### Does a finer sampler repair more detail?

![The first eight of 24 paired 10k diffusion portraits rendered with 18 and 40 Heun steps](figures/diffusion-10000-solver.png)

The EDM authors use 40 steps for their 64 px face models. We kept the 10k EMA weights, noise schedule and 24 initial noises fixed and ran both step counts on CPU. The median mean absolute pixel change was **1.25 on a 0–255 scale**. Mean Laplacian variance went from **8,594 to 7,927**, with a decrease in all 24 portraits. This measures local intensity variation and can respond to both ink edges and noise. Look at the glasses in column 4 and the eye colours in column 8. The main structures and errors persist across the two rows. We retain 18 steps for interim reviews of this run. [Official EDM sampling examples](https://github.com/NVlabs/edm#pre-trained-models) · [Paired measurements](../research-results/resolution64/study/diffusion-10000-solver/paired-sampler-readings.csv)

### Repeat the solver test at 22,500 updates

At 22,500 updates we repeated the fixed-noise comparison on 64 new inputs. Running 40 instead of 18 Heun steps changed a median of **1.19 RGB levels out of 255**. The paired comparisons give no clear visual gain, so the faster 18-step sampler remains the default for checkpoint reviews.

![Eight identical starting noises generated at 18 and 40 Heun steps](figures/diffusion-22500-heun40.png)

Use `scripts.compare_anime_diffusion_samplers` with the 22,500-update EMA, `--count 64 --steps 18 40 --seed 231071 --device mps`. Shuffle the first 24 pairs with seed 231072. Draw 20 screened validation references with seed 231073 and mix them with generated indices 24–43 at 18 steps and 44–63 at 40 steps using seed 231074. [Source indices](../research-results/resolution64/study/diffusion-22500-heun40-231071/source/source-indices.csv)

### A little fresh noise during sampling

The deterministic sampler follows one path from the starting noise. EDM Algorithm 2 temporarily adds noise and then takes a denoising step from that noisier state. At a step with noise level `σ`, we set `σ̂ = (1 + γ)σ` and add independent Gaussian noise with standard deviation `√(σ̂² − σ²)`. The variance of the existing and added noise then sums to `σ̂²`. Here `γ = 3/18` only for `0.1 ≤ σ ≤ 4`. At `σ = 1`, the sampler moves to `σ̂ ≈ 1.17` by adding noise with standard deviation about 0.60. [Karras et al., §4 and Algorithm 2](https://proceedings.neurips.cc/paper_files/paper/2022/file/a98846e9d9cc01cfb87eb694d946ce6b-Paper-Conference.pdf#page=7)

The two arms use the 15,000-update checkpoint, 64 identical starting tensors and the same 18 solver steps. The second arm draws the added noise from a separate recorded seed. The paper reports a risk of losing fine detail with excessive resampling. We compare eye geometry, repeated portraits and blinded visual preferences to see how this setting behaves on anime drawings.

![Eight matched portraits drawn with deterministic Heun and with noise reintroduced between selected steps](figures/diffusion-15000-churn.png)

Compare the mouth in column 4 and the iris shapes in column 3. The median absolute RGB change was 25.50 levels on a 0–255 scale, so the second draw can differ substantially even with the same initial noise. The figure uses the first eight pairs from this review.

Among the 50 inputs eligible in both groups, the number with a large iris colour gap fell from **15 to 11** and the number with a large aperture gap fell from **6 to 3**. The median near-frontal face-shape error rose from **0.0562 to 0.0605**, compared with **0.0386** for the validation reference. The paired results describe one extra-noise seed and do not establish improvement across facial poses. [Eye changes on matched inputs](../research-results/resolution64/study/diffusion-15000-churn/eye-crossings.csv) · [Face-shape measures](../research-results/resolution64/study/diffusion-15000-churn/anatomy.csv)

Close pairs in Inception features fell from **112 to 101**, with 21 in the real reference. Inception recall rose from 0.297 to 0.453, precision fell from 0.922 to 0.859, and coverage held at 0.938. Squared MMD rose from **0.0157 to 0.0167**. The sample sets contained zero exact RGB or close dHash matches to training. Here the visual preferences and eye counts favour added noise, while the distribution and shape measurements give a mixed result. [Feature metrics](../research-results/resolution64/study/diffusion-15000-churn/features.csv) · [Close pairs](../research-results/resolution64/study/diffusion-15000-churn/repetition.csv) · [Training neighbours](../research-results/resolution64/study/diffusion-15000-churn/training-neighbour-summary.csv)

### Repeat churn with the 20,000-update model

The earlier churn test won more pairwise decisions at 15,000 updates. We repeated the same noise setting on the 20,000-update EMA with 64 matched inputs and an independent churn seed. The median absolute RGB change was **24.26 levels**. In 55 jointly eligible pairs the iris flag count stayed at one, and the aperture flag count moved from five to three. Squared MMD moved from 0.0161 to 0.0130, while feature precision dropped from 0.828 to 0.766. [Paired eyes](../research-results/resolution64/study/diffusion-20000-churn3-review/eye-crossings.csv) · [Feature scores](../research-results/resolution64/study/diffusion-20000-churn3-review/features.csv)

![Eight matched 20,000-update portraits with and without noise added during sampling](figures/diffusion-20000-churn3.png)

In two reviews of the same 24 shuffled pairs, the ordinary draw won 20 decisions, churn won ten and 18 were ties. Extra noise sometimes changed the hair, pose and expression along with the eyes. Fine eyes added in one portrait came with a less coherent face in others. We retain the deterministic draw as the head-to-head reference.

## Can a second pass clean up the hair and clothes?

![The SDEdit authors' diagram of adding noise to an input before denoising it](https://sde-image-editing.github.io/images/sde_stroke_generation.jpg)

*Figure from the SDEdit project page. The reverse process starts from a partly noised guide image. The amount of noise controls how much of the original structure the model has to reconstruct.* [Project figure](https://sde-image-editing.github.io/#introducing-sdedit-a-powerful-image-synthesis-and-editing-technique)

We apply the same starting idea to a repaired portrait `x₀`, scaled to `[−1, 1]`. The 10k denoiser starts at `xσ = x₀ + σ ε`, where `ε` is standard Gaussian noise and `σ = 0.25`. We solve with 18 deterministic EDM Heun steps. After the pass, we restore the original pixels around both eyes and the mouth. A four-pixel feather blends the restored regions into the denoised surroundings. In the expression below `m` is 1 inside those regions and falls to 0 across the feather.

```text
edited image = m × original repair + (1 − m) × denoised image
```

The aim is to preserve the face repair while giving the model a chance to redraw fine details around it. We use the same 32 inputs and Gaussian draws at `σ = 0.25` and `σ = 0.55`. Both runs exclude repaired portraits shown in the earlier source screen. The refinement side is shuffled for each pair and reused at both noise strengths. [SDEdit paper](https://arxiv.org/abs/2108.01073) · [Experiment script](../../scripts/refine_anime_portraits.py)

![The first eight repaired portraits before the pass, after unrestricted denoising, and after restoring the eye and mouth regions at sigma 0.55](figures/diffusion-10000-refinement-055.png)

Both settings preserve every pixel inside the eye and mouth masks, which cover a median of 16.1% of the image. The extra noise changes colour and local edge contrast. Compare the collar in column 3 across the first and third rows. Its contours still have the same structure. These comparisons test two noise strengths on the same early denoiser and portraits.

## What if we draw four and keep one?

The best-looking drawing might already be in the model's output. The question is how to choose it without favouring too many variations of the same face. Kynkäänniemi et al. rank a synthetic image by its proximity to the neighbourhoods of real images in feature space. The figure shows how their rule separates the extremes in BigGAN. [Original paper, §5](https://arxiv.org/html/1904.06991#S5)

![High- and low-scoring BigGAN samples from eight classes, from Figure 8 of Kynkäänniemi et al.](../research-figures/kynkaanniemi-realism-figure8.png)

For a training portrait `i`, let `rᵢ` be the distance to its third nearest training neighbour. For a new portrait `x`, let `dᵢ(x)` be its feature distance to that training portrait. The score is the largest `rᵢ / dᵢ(x)` across the half of training portraits with the smallest neighbourhoods. If a neighbourhood has radius 0.30 and the new portrait is at distance 0.20, its ratio is 1.50. A high score says the features look locally familiar. Keeping one high-scoring portrait per quartet costs four model draws. [Kynkäänniemi et al., Eq. 3](https://proceedings.neurips.cc/paper_files/paper/2019/file/0234c510bc6d908b28c70ff313743079-Paper.pdf#page=8)

The pilot shuffles 224 cached diffusion portraits from disjoint noise draws, all with the same eye and mouth repair, into 56 groups of four. It takes the first portrait as the ordinary draw, evaluates the highest score, and tests a version that penalises similarity to portraits already selected. We rank with normalised SqueezeNet features pooled over a 2 × 2 spatial grid using 512 screened training references. A separate Inception encoder measures the three output sets against the same 56 screened validation drawings. [SqueezeNet](https://arxiv.org/abs/1602.07360) · [Selection script](../../scripts/select_anime_diffusion_portraits.py)

Let `s` be a candidate's largest cosine similarity to any portrait already selected, and `c` the 99th percentile of cosine similarities among training-reference pairs. We subtract half of the distance `s` has travelled from `c` to 1, clipped to `[0, 1]` before multiplying by half. For example, `c = 0.70` and `s = 0.85` give a penalty of 0.25. A candidate below the cutoff keeps its full score. Since the comparison uses earlier choices, the fixed quartet order matters.

![Three choices for the first eight quartets where the diversity penalty changed the highest-score choice](figures/diffusion-7500-selection.png)

| Choice | Feature precision ↑ | Feature coverage ↑ | Close Inception pairs ↓ |
| --- | ---: | ---: | ---: |
| Real validation | Reference | Reference | 16 |
| Ordinary draw | 0.768 | 0.804 | 146 |
| Highest score | 0.911 | 0.875 | 326 |
| Score with diversity | 0.839 | 0.875 | 225 |

The highest-score rule improves precision even under the other encoder and selects more similar portraits. The diversity rule changes 19 of 56 choices and reduces the close-pair count by 31% relative to score alone. Both choices still select more pairs of similar drawings than the ordinary draw. Close pairs here fall below a cosine-distance cutoff set at the first percentile of validation pairs. Each group had zero exact RGB matches or close-hash matches to training. [Feature metrics](../research-results/resolution64/study/diffusion-7500-repair-selection/metrics.csv) · [Training-neighbour counts](../research-results/resolution64/study/diffusion-7500-repair-selection/training-neighbour-summary.csv)

In each 24-pair panel we hide the choice labels and compare only quartets where the rule changes the ordinary draw. With the diversity rule the counts were 8 versus 4, with 12 ties. The pairs reused cached drawings. We use fresh starting noise for an absolute source comparison.

![Eight real validation portraits, eight ordinary repaired draws, and eight repaired and ranked draws from separate quartets](figures/diffusion-10000-fresh-selection.png)

We generated 256 fresh portraits from the 10k EMA and ran the same eye and mouth repair on each one. The repair reduced eye-window chroma gaps above 20 from **120 to 21**. The generated groups use separate quartets, so the same proposal appears in at most one group. Every source label was hidden during review.

 Hair texture, garment shapes and the joins to the neck still exposed the source for many images.

On the full 64-output groups, the same rule increased feature coverage from `0.719` to `0.828` and reduced close feature pairs from **256 to 207**. Precision decreased from `0.797` to `0.766`. The highest-score rule reached precision `0.875` and had **293** close feature pairs. The diversity variant is the more useful candidate for a subsequent source screen because it covers more validation neighbourhoods and leaves fewer similar pairs. [Feature measurements](../research-results/resolution64/study/diffusion-10000-fresh-selection/metrics.csv)

## Can we learn to restore a damaged contour?

Hair and clothes remain difficult to redraw because the model sees the final distorted stroke, without a target for how the original artist might have drawn it. To get paired supervision we start with real training drawings, displace and blur strokes in two random areas outside the face, and ask the network to recover the original. This borrows the training-pair idea from Real-ESRGAN. The authors model camera and scaling artifacts for super-resolution, while our 64 px pilot uses local displacements and blur to approximate broken or muddy linework. [Real-ESRGAN, §3 and Figure 2](https://arxiv.org/html/2107.10833v2#S3)

![The Real-ESRGAN authors' training diagram for constructing synthetic degradations](https://arxiv.org/html/2107.10833v2/overview_degradation.png)

We initialise the network with the earlier repair U-Net. The input `u` contains the distorted drawing and `h` supplies landmark heatmaps. The network predicts a bounded RGB correction. The mask `m` is zero inside the protected face rectangle and blends into the surrounding hair, neck and background. A zero-initialised output layer starts training at the identity.

```text
restored image = clip(u + 0.25 × m × Rθ(u, h), −1, 1)
training loss = weighted RGB MAE + 0.5 × weighted gradient MAE
```

The gradient term compares the change from one pixel to the next in each direction. If the true drawing goes from 40 to 100, a predicted change from 50 to 90 has gradient error `|60 − 40| = 20` on the 0–255 scale. Errors are weighted toward the degraded areas. The validation test uses new distortions on 128 screened drawings. [Restoration script](../../scripts/train_anime_context_repair.py)

![Held-out validation portraits, artificial distortions, a sharpening filter and learned restoration](figures/diffusion-context-repair-validation.png)

The CPU pilot ran for **384 updates of 12 portraits**. Four training crops and two validation crops had landmarks whose protected rectangle covered the full image. The retry handles these crops as identity cases. The validation error on newly distorted real crops fell from **16.876** to **16.002 RGB levels**. A 3 × 3 sharpening control reached **16.375**. The corresponding gradient errors were 13.207, 12.573 and 12.655. [Training log](../research-results/resolution64/study/diffusion-context-repair-10k/training.csv) · [Validation measurements](../research-results/resolution64/study/diffusion-context-repair-10k/validation.csv)

![Repaired anime portraits before and after learned exterior restoration](figures/diffusion-context-repair.png)

The median change on the generated portraits was **0.314 RGB levels**. Every protected pixel retained its original value. The simulated distortions gave the model a learnable restoration task, while the real generation errors still left a gap in hair, clothing and neck structure. [Review evidence](../research-results/resolution64/study/diffusion-context-repair-10k/)

## Can a rough layout guide the full drawing?

SR3 starts from noise and builds a detailed image while seeing a small guide image. Ho et al. use noisy guides during training so a second-stage model can accept a guide made by another generator. We test that idea at native 64 px. We pool an existing generated image into a 16 × 16 colour layout. A denoiser starts from a new random input and receives only that coarse layout. [SR3, §2](https://arxiv.org/html/2104.07636v2#S2) · [Cascaded diffusion and conditioning augmentation](https://arxiv.org/html/2106.15282)

![Ho and colleagues show a diffusion cascade adding detail to a dog image at 32, 64 and 256 pixels](figures/ho-cascade-figure1.png)

*The next stage takes the smaller image as a guide. Our two-stage pilot makes a single jump from a pooled 16 px guide to a 64 px portrait. Figure 1 cropped from Jonathan Ho, Chitwan Saharia, William Chan, David J. Fleet, Mohammad Norouzi and Tim Salimans, JMLR 2022.* [Original figure](https://www.jmlr.org/papers/volume23/21-0635/21-0635.pdf#page=1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

For a clean training drawing `x`, the image condition is `g = upsample(avgpool₄(x) + η)`. The noise standard deviation for `η` is sampled between 0 and 0.20 on the `[−1, 1]` scale. The condition is withheld on 25% of training examples. A new bias-free convolution adds `Conv(g)` to the first U-Net feature map. Zero initial weights preserve the parent denoiser's predictions at the start. We checked that withholding the guide and supplying an all-zero guide produce identical outputs even after the projection weights change.

For held-out denoising we compare matching, swapped and withheld guides on the same noisy real validation inputs. For the generation check we hold the trained weights and the starting noise fixed and supply or withhold a generated guide. This tests whether the denoiser uses a coarse portrait layout, with visual quality assessed separately. [Conditional denoising script](../../scripts/train_anime_layout_diffusion.py)

After 384 updates from the 10,000-step EMA, we tested denoising on 128 held-out real images. At noise level `σ = 3`, mean absolute RGB error was **25.72** intensity levels with the correct layout, **30.76** with the layout withheld and **37.48** with a layout from another image. In 24 paired generations, supplying a generated guide reduced the median 16 px layout error from **53.18 to 27.32**. The guide can steer the portrait towards a specific arrangement of colours and shapes. [Validation results](../research-results/resolution64/study/diffusion-layout-10k/validation.csv) · [Per-portrait layout errors](../research-results/resolution64/study/diffusion-layout-10k/layout-mae.csv)

![Eight matched sets with the 16 px guide, unconditional parent, fine-tuned model without the guide and fine-tuned model with the guide](figures/diffusion-layout-10k.png)

*Each column uses the same fresh starting noise for the three full-resolution drawings. Its low-resolution guide comes from a separate generated portrait.*

The original parent provides the more informative visual comparison. The fine-tuned model received a guide on 75% of updates, so withholding it at inference could make that arm unnecessarily weak. This showed up in the reviews of 24 shuffled pairs per comparison.

The reviews show a sizable difference only when both arms use the fine-tuned weights. The parent comparison gives little evidence of a visual gain and the guided route also needs a separate generation for its layout. A 16 px guide can carry the position and colours of a face while leaving eye shape, expression, and thin strands unresolved. These are small, model-assisted reviews. The guided portraits appeared in both panels.

### Use a grayscale face as the guide

The earlier layout test used colour from a compact generated crop. This follow-up fits a grayscale condition to the 32,500-update EMA, using only the screened real training split. T2I-Adapter motivates the small projections at four resolutions. The original denoiser weights stay frozen. A zero or omitted guide gives exactly the original denoising prediction, which we verified with a real checkpoint on the Apple GPU before and after an optimiser step. [T2I-Adapter, §3](https://arxiv.org/abs/2302.08453) · [Training code](../../scripts/train_anime_layout_diffusion.py)

```text
Y = 0.299 R + 0.587 G + 0.114 B
guide = bilinear_upsample(avgpool4(Y))
```

The pooled map is 16 × 16. Four trained projections add its signal to the encoder at 64, 32, 16 and 8 px. During training, 25% of maps are zeroed and the others get Gaussian noise with standard deviation sampled from 0 to 0.20. The denoising noise uses `log σ` with mean 0.2 and standard deviation 0.9. The separate noise in the guide reduces dependence on exact source pixels, as in conditioning augmentation for a diffusion cascade. [Ho et al., §§2–3](https://www.jmlr.org/papers/v23/21-0635.html)

At sampling time, take 24 layouts from screened TWDNEv3 portraits. Compare the same starting noise with the guide omitted, supplied and reflected horizontally. The reflection keeps the histogram of luminance values fixed and swaps the placement of the facial features. A shift in the detected head direction tests whether the guide controls a spatial relationship. Assessing the appearance of the new drawing separately keeps the result clear about the role of the external guide. [Source checkpoint and crop provenance](08-face-generators-and-transfer.md#what-survives-an-eightfold-reduction)

Run `python -m scripts.train_anime_layout_diffusion "$ema_32500" --out "$luma_run" --scaffolds "$screened_teacher" --frozen-luma --steps 640 --batch 8 --seed 353041 --device mps` with `--reviewed-exclusions` set to the [combined crop ledger](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/training-exclusions.csv).

To score the head turn, run `python -m scripts.evaluate_anime_layout_pose "$luma_run/portraits.npz" "$screened_teacher" --out "$luma_pose" --probe "$probe"`. Compare the two guided draws with the same unguided draw. The turn score uses cases where both views of the source show clear and opposite turns, with `|yaw| ≥ 0.2`. It reports the direction and size of the change in the detected turn. Image-space `yaw` here is a ratio of landmark distances. [Pose evaluation](../../scripts/evaluate_anime_layout_pose.py)

After 640 updates, all **335** original state tensors still matched exactly. The run fitted **40,320** guide parameters. On 128 held-out reconstructions at `σ = 3`, RGB error fell from **27.91** with the guide withheld to **25.73** with the correct guide. A guide from a different portrait raised it to **31.46**. At `σ = 0.5` the correct guide increased error from **11.19 to 11.46**. The guide has more useful information when the input contains more noise. [Frozen weight check](../research-results/resolution64/study/diffusion-32500-luma-layout/frozen-weights.json) · [Validation results](../research-results/resolution64/study/diffusion-32500-luma-layout/validation.csv) · [Training readings](../research-results/resolution64/study/diffusion-32500-luma-layout/training.csv)

![Eight grayscale TWDNEv3 guides, with matched draws made without the guide, with the guide, and with its reflection](figures/diffusion-32500-grayscale-layout.png)

*Each column uses identical noise in all three portrait rows. The maps above them come from screened TWDNEv3 draws. [Source and crop procedure](08-face-generators-and-transfer.md#what-survives-an-eightfold-reduction)*

On the 24 fresh draws, the median grayscale layout error fell from **62.19** to **30.13** levels with the guide. After a reflection, the face detector found the expected change in head direction in **2 of 6** clearly turned source pairs. Its median absolute change in the image-space turn ratio was **0.056** in those six. The independent probe found no cases meeting the same clear-turn criterion. Both probes report small drops in point error on their larger set of jointly usable frontal and turned faces. This result shows control over broad light and dark areas. The effect on head direction is weak on this draw. [Per-image layout error](../research-results/resolution64/study/diffusion-32500-luma-layout/layout-mae.csv) · [Face landmarks](../research-results/resolution64/study/diffusion-32500-luma-layout/guide-accuracy.csv) · [Reflection test](../research-results/resolution64/study/diffusion-32500-luma-layout/paired-turns.csv)

Dark patches cross one eye in several guided examples. This comparison retains the ordinary sampling recipe as the quality reference.

### Release the grayscale guide early

Reuse the same 24 noises and source layouts. Switch to the unconditional prediction at noise levels below `σ = 1.5`. With the original grayscale map in `conditioned`, call `sample(model, noise, steps=18, conditioned_model=conditioned, condition_min_sigma=1.5)`. Repeat using the reflected map. The cutoff changes median RGB by **8.09 levels** relative to guiding throughout. Layout error rises from **30.13 to 35.21**. The head-turn result stays at **2 of 6** with the main detector. Some shaded patches are lighter, and the eyes in columns 6 and 7 still overlap the hair. This test measures layout and pose on the same draws as the full guide. [Per-image changes](../research-results/resolution64/study/diffusion-32500-luma-layout/early-release/paired-rgb.csv) · [Layout error](../research-results/resolution64/study/diffusion-32500-luma-layout/early-release/layout-error.csv) · [Turn result](../research-results/resolution64/study/diffusion-32500-luma-layout/early-release/turn-summary.csv)

![Eight matched inputs sampled without a grayscale guide, with it throughout and with it at high noise only](figures/diffusion-32500-grayscale-early-release.png)

## Do longer runs improve whole-face structure?

At 12,500 updates we drew 64 portraits from fresh noise and used exactly the same noises and 18-step solver with the 10,000-update EMA. No image was repaired or ranked. An external landmark detector marked 28 points on each generated portrait and on 64 held-out real portraits.

For each eye, aperture `a` is the upper-to-lower eyelid distance divided by the width between the corners. The gap `|log(a_left / a_right)|` is symmetric under swapping left and right. A gap above `0.5` corresponds to one eye having over 1.65 times the relative opening of the other. We count it only when both eyes are confidently visible and open and the estimated head orientation is near frontal. At other orientations we compare the whole-face landmarks with the typical residuals for that pose, fitted from screened training annotations. The pose proxy uses the nose's horizontal offset from the cheek midpoint. [Landmark geometry](../../src/face_balance.py) · [Eye screen](../../scripts/audit_anime_diffusion_eyes.py)

![Eight held-out reference portraits, eight fresh portraits at 10,000 updates and the same noises drawn at 12,500 updates](figures/diffusion-12500-comparison.png)

| Group | Both eyes open, near frontal | Large colour gaps | Large aperture gaps | Near-frontal median shape error |
| --- | ---: | ---: | ---: | ---: |
| Real validation | 47 | 1 | 1 | 0.0282 |
| 10,000 updates | 56 | 30 | 10 | 0.0645 |
| 12,500 updates | 56 | 23 | 3 | 0.0632 |

The later checkpoint reduced measured eye differences on this batch, while its median near-frontal shape error remained more than twice that of real portraits. Only eight generated portraits in each group had a confident landmark fit outside the near-frontal band, compared with 16 validation portraits. That makes the result at those angles exploratory. Uneven contours, patchy skin and fragmented clothing still show up even on portraits with more similar eyes.

The model can draw convincing individual portraits, and artefacts still reveal its source across the batch. This screen used different samples from the paired review.

### A fresh comparison at 15,000 updates

We drew 64 matched inputs with seed `153071` at 12,500 and 15,000 updates. Large eye colour gaps fell from **22 of 56** to **16 of 58** eligible portraits. Among the 55 inputs eligible at both checkpoints, 10 crossed below the colour-gap threshold and 3 crossed above it. An exact paired test asks whether the 13 crossings split equally between the two directions. The two-sided probability of seeing a split at least as uneven under that assumption is 0.092. Aperture gaps changed from **1 to 2**. The median near-frontal face-shape error was **0.0593** for the earlier checkpoint, **0.0567** for the later checkpoint and **0.0344** for the validation reference. The other-angle samples were too few to judge that part of the distribution reliably. [Pose and eye measurements](../research-results/resolution64/study/diffusion-15000-review/anatomy.csv) · [Paired eye thresholds](../research-results/resolution64/study/diffusion-15000-review/eye-crossings.csv)

![Clean reference drawings and matched 12.5k and 15k portraits](figures/diffusion-15000-comparison.png)

Neither chose the later image on this panel. A separate mixed-source set used 32 generated and 32 validation portraits. Broken glasses, unequal eye shapes and diffuse neck outlines still stood out.

On these 64 matched samples, Inception-based squared MMD moved from **0.0190 to 0.0144**. The count of close pairs in Inception features moved from **222 to 158**, compared with **21** for the reference. Coverage moved from **0.984 to 0.969**. We found zero exact RGB matches and zero matches within three dHash bits of a training drawing in either generated set. The feature comparisons describe a small sample and a particular encoder. [Feature metrics](../research-results/resolution64/study/diffusion-15000-review/features.csv) · [Pair counts](../research-results/resolution64/study/diffusion-15000-review/repetition.csv) · [Training matches](../research-results/resolution64/study/diffusion-15000-review/training-neighbour-summary.csv)

Visual screening found a torso crop (`data/6662.png`) that had matched landmarks in the reference pool. We excluded it from this reference draw, filled the list from the original seeded permutation and visually checked the regenerated gallery. The generated images and the shuffled pair key were identical across the two evaluations. The original archive, split membership and historical metrics remain available for reproduction. [Reference exclusion](../research-results/resolution64/study/diffusion-15000-review/excluded-references.csv) · [Reviewed indices](../research-results/resolution64/study/diffusion-15000-review/source/validation-indices.csv)

### A fresh comparison at 17,500 updates

We sampled 64 new inputs with seed `178031` at 15,000 and 17,500 updates. Among the 53 inputs eligible at both checkpoints, large iris colour gaps fell from **15 to 7**. Ten pairs crossed below the threshold and two crossed above it. The median near-frontal face-shape error moved from **0.0562 to 0.0558**, compared with **0.0386** on the screened validation reference. The shape error for other angles also fell in this draw, where only nine images in each generated set passed the fit check. [Anatomy](../research-results/resolution64/study/diffusion-17500-review/anatomy.csv) · [Paired eye changes](../research-results/resolution64/study/diffusion-17500-review/eye-crossings.csv)

![Eight fresh inputs passed through the 15,000-update and 17,500-update EMA](figures/diffusion-17500-comparison.png)

These are two reviews of the same 24 pairs. Squared Inception MMD fell from **0.0157 to 0.0139**. Close Inception pairs moved from **112 to 95**, with 21 in the real reference. Coverage rose from 0.938 to 0.953, while precision fell from 0.922 to 0.859. Both checkpoints can still produce distorted eyes, broken nose outlines and patches at the cheeks.

### A fresh comparison at 20,000 updates

We drew 64 new noises with seed `208031` and passed each through the 17,500- and 20,000-update checkpoints. Among 47 inputs with both eyes visible and open at both checkpoints, large iris colour gaps fell from **4 to 1** and large aperture gaps fell from **5 to 4**. The later near-frontal median shape error was 0.0553, compared with 0.0593 earlier and 0.0343 in validation. At other angles it rose from 0.0588 on 12 eligible draws to 0.0664 on 16. Those small groups have different membership. [Paired eye changes](../research-results/resolution64/study/diffusion-20000-review/eye-crossings.csv) · [Pose and eye measurements](../research-results/resolution64/study/diffusion-20000-review/anatomy.csv)

![Eight fresh noises drawn at 17,500 updates and at 20,000 updates](figures/diffusion-20000-comparison.png)

Squared Inception MMD fell from **0.0123 to 0.0092** on this reference draw. Close feature pairs rose from **136 to 150**, compared with **21** real pairs. Portraits with fused frames or eyes and broken jaw shading were still easy to spot. The later checkpoint is the stronger unconditional reference for this batch. Its visual quality varies by input, and the close-pair count still far exceeds the real one.

![A repaired iris and three pairs with persistent eye, cheek and frame defects](figures/diffusion-20000-examples.png)

The first column restores a visible iris on the left side of the image. In the second, a blue patch still spreads from the eye into the cheek. The third keeps a sharp break between the skin and the shadow beside the jaw. In the last column the dark frame line still blends into hair and lashes. These are selected examples from paired inputs 5, 7, 17 and 20. They show which defects the later training can fix and which survive.

### A fresh comparison at 22,500 updates

On 64 new inputs, squared Inception MMD fell from **0.0112 to 0.0097**. Close feature pairs fell from 103 to 99, compared with 21 in held-out drawings. The median near-frontal shape residual fell from **0.0601 to 0.0557**, with **0.0295** in validation. Large iris-colour gaps rose from two to four and large aperture gaps rose from four to five on 52 jointly eligible faces. These changes point in different directions. [Features](../research-results/resolution64/study/diffusion-22500-review/features.csv) · [Close pairs](../research-results/resolution64/study/diffusion-22500-review/repetition.csv) · [Paired eyes](../research-results/resolution64/study/diffusion-22500-review/eye-crossings.csv) · [Face shapes](../research-results/resolution64/study/diffusion-22500-review/anatomy.csv)

![The same eight fresh inputs at 20,000 and 22,500 updates](figures/diffusion-22500-comparison.png)

Broken glasses rims, irises cut by hair and uneven cheek shading remain visible at 22,500 updates. The independent groups here are small. The goal is a reliable visual improvement across several draws.

### A fresh comparison at 25,000 updates

We generated 64 new inputs at the two checkpoints. Each generated group used its own disjoint inputs outside the paired panel. Three preferences went to the earlier checkpoint and one to the later checkpoint. This panel supports plausible individual outputs and a small number of visible failures at both checkpoints.

![The same eight fresh noise inputs at 22,500 and 25,000 updates](figures/diffusion-25000-comparison.png)

Squared Inception MMD rose from **0.0079 to 0.0099** and close feature pairs rose from **62 to 66**, compared with 21 in the held-out group. On 49 jointly eligible faces, large iris gaps stayed at two and aperture flags rose from five to six. The estimated median shape error fell from 0.0728 to 0.0621 on the other-angle groups of 11 portraits, compared with 0.0603 in the real group. Near-frontal median error moved from 0.0535 to 0.0553. The effects vary by measurement and group. [Feature scores](../research-results/resolution64/study/diffusion-25000-review/features.csv) · [Eye checks](../research-results/resolution64/study/diffusion-25000-review/eye-crossings.csv) · [Pose-aware face shapes](../research-results/resolution64/study/diffusion-25000-review/anatomy.csv)

![Eight new matched noise inputs from the independent replication](figures/diffusion-25000-replication.png)

A second draw of 64 inputs produced a near tie in squared MMD, **0.0092 to 0.0093**, and reduced close feature pairs from **153 to 127**, with 21 in held-out drawings. Large iris gaps increased from one to three and large aperture gaps stayed at three across 53 jointly eligible faces. Both draws support retaining the 22,500-update gallery as the visual reference and continuing training.

### Continue after dropping confirmed non-faces

We started a screened continuation from the 20,000-update EMA. Its training loader uses 13,469 portraits after excluding the four confirmed non-face training crops from the audit. The same ledger marks four validation crops for exclusion. Retained split assignments stay fixed. The starting EMA reflects earlier training. The comparison below combines the effects of training another 600 updates, restarting the optimiser and excluding the flagged crops. [Exclusion ledger](../research-results/resolution64/study/portrait-crop-audit/exclusions.csv)

![Eight matched portraits before and after 600 additional updates on screened data](figures/diffusion-20000-screened-600.png)

Across 64 fresh matched draws, large eye opening gaps fell from **5 to 2** on 55 jointly eligible inputs. Close feature pairs fell from **201 to 117**, compared with 21 in the real validation group. Squared Inception MMD went from 0.0161 to 0.0155 and manifold precision went from 0.828 to 0.766. In two reviews of 24 shuffled pairs, the continuation won six decisions, the starting EMA won five and 37 were ties. The diversity measure improved on this draw. Both settings could still distort an eye or the line of a glasses frame.

![Eight matched portraits from the starting EMA and the screened checkpoints at 600 and 1,200 additional updates](figures/diffusion-20000-screened-1200.png)

At **1,200** extra updates, squared Inception MMD was **0.0134** on the same samples and reference, down from 0.0161 at the starting EMA and 0.0155 at 600. Close pairs numbered **176**, between the starting 201 and the 600-update result of 117. One real drawing looked familiar. Leaving that tile out gives 43 correct classifications out of 63. Hair that crosses the eyelids and broken frames still stood out.

![Eight matched portraits from the parent and the screened continuation after 1,800 updates](figures/diffusion-20000-screened-1800.png)

At **1,800** extra updates, the count of close pairs fell to **94** on the same draws. Real validation had 21. Squared MMD was 0.0151 and feature precision fell from 0.828 at the parent to 0.734. Among 56 jointly eligible faces, aperture flags rose from **4 to 8**, while the large iris-gap count stayed at one. The lower repetition count came with more visible defects on this panel.

At **2,400** extra updates we changed the sample seed and validation draw. Squared Inception MMD rose from **0.0065 to 0.0076** within this matched comparison. Close pairs fell from **61 to 55**, with 21 real pairs. Both large iris colour gaps and large opening gaps fell from four to three on 50 jointly eligible faces. Across two reviews of 24 shuffled pairs, the continuation won four decisions, the parent won three and 41 were ties. The two branches keep much the same drawings at this point. Some images in both rows still have broken frames and poorly joined contours.

![The same eight fresh starting noises, before and after 2,400 updates](figures/diffusion-20000-screened-2400.png)

### Draw four and choose one at 20,000 updates

We drew 128 portraits from the ordinary 20,000-update EMA with two disjoint seeds and divided them into 32 random quartets. From each quartet, the selection rule looks for a high feature score and checks for repeats. The eye screen changed five of 32 choices. It reduced the number flagged by either eye measure from five to zero, with 29 eligible portraits in each selection. That screen uses the same measurements to choose and to count flags.

![Eight quartets showing an ordinary draw and the final selected portrait](figures/diffusion-20000-rank-pilot.png)

Squared Inception MMD moved from 0.0191 for the ordinary draw to 0.0134 after the score-and-diversity rule and to 0.0145 with the eye screen added. The final group had 10 close pairs, compared with 20 ordinary and five real pairs. These results describe a 32-portrait pilot with four draws per kept image. The shared generator weights are unchanged during selection. [Pilot metrics](../research-results/resolution64/study/diffusion-20000-rank-pilot-208061/metrics.csv)

### Repeat the ranking at 25,000 updates

We drew 256 fresh portraits and grouped them into 64 random quartets. The eye screen changed five of the 64 score-and-diversity choices. Among 56 eligible portraits in each of those groups, the number flagged for either eye measure fell from seven to two. The ordinary draws had 13 flags among 56 eligible faces. The same measures help choose and count these flags. [Eye readings](../research-results/resolution64/study/diffusion-25000-rank-255032/anatomy.csv) · [Five replacements](../research-results/resolution64/study/diffusion-25000-rank-255032/changed.csv)

![Eight selected quartets comparing one ordinary 64 px sample with one ranked and screened sample](figures/diffusion-25000-ranked.png)

The optional ranking reduces flagged cases in this run.

Close Inception feature pairs fell from **113 to 64**, with 21 among the held-out portraits. Coverage fell from **0.875 to 0.844**, and squared MMD went from **0.0135 to 0.0134**. Feature-space repetition and breadth of coverage capture different effects. The landmark check counted seven reliable turned faces in both arms. Their median shape error moved from **0.0742 to 0.0602**, with **0.0641** among five held-out turns. These groups are small and the eye screen acts only on open, near-frontal faces. [All four selection settings](../research-results/resolution64/study/diffusion-25000-rank-255032/metrics.csv) · [Shape checks by pose](../research-results/resolution64/study/diffusion-25000-rank-255032/pose-summary.csv)

## Guide only while details are forming

Kynkäänniemi et al. found that restricting classifier-free guidance to an intermediate noise range could improve image quality and reduce denoiser calls. We test a related idea with two unconditional checkpoints from this project. The older network at 10,000 updates provides the reference correction for the 12,500-update EMA. We keep the same 24 fresh starting noises and compare the raw model, autoguidance at `w = 1.5` throughout sampling, and the same weight only at `0.2 ≤ σ ≤ 4`. [Guidance intervals, NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/hash/dd540e1c8d26687d56d296e64d35949f-Abstract-Conference.html)

With no guidance our 18-step solver calls the main denoiser 35 times. The interval adds 10 calls to the older network, while the full-range variant adds 35. The range is a pilot setting. The optimal range can differ with the data and model.

![The same eight portraits without guidance, with guidance in the middle, and with guidance throughout sampling](figures/diffusion-12500-interval.png)

The median absolute RGB change from the raw draw was **1.71 of 255** with the interval and **4.09** with full-range guidance. Large eye colour gaps occurred in 12 of 22 eligible raw portraits, 10 of 22 with the interval, and 9 of 21 with full-range guidance.

### Use a much earlier guide for the 20,000-update model

The earlier interval test paired two fairly close checkpoints. Here the guide uses the same architecture and one eighth of the updates. For the same noisy portrait, write the prediction as `D₂₀₀₀₀ + (w − 1) × (D₂₀₀₀₀ − D₂₅₀₀)`. At `w = 1.5`, we add half the difference between the later and early predictions. We apply this to the whole image only at `0.5 ≤ σ ≤ 4`. The 64 starting noises are shared with the screened-continuation comparison. A second weight of 2 is an exploratory 16-portrait check on the same noise prefix. The reference studies different networks and datasets. This pilot tests whether the much earlier guide improves iris, mouth and jaw shape in these anime portraits. [Autoguidance ablations, §5.1](https://arxiv.org/html/2406.02507v3#S5.SS1) · [Guidance intervals, §3.1](https://arxiv.org/html/2404.07724v2#S3.SS1)

![Eight matched portraits with and without the much earlier guide at weight 1.5](figures/diffusion-20000-autoguide2500-w15.png)

At `w = 1.5`, squared Inception MMD fell from **0.0161 to 0.0084** on the same 64 draws and validation reference. Close feature pairs fell from 201 to 149, compared with 21 real pairs. The median RGB change was **5.01 levels**, and both eye flag counts stayed the same on 55 jointly eligible inputs. This makes the feature improvement worth testing on fresh noise.

![Eight same-noise comparisons without guidance and with the much earlier guide at weight 2](figures/diffusion-20000-autoguide2500-w2-pilot.png)

At `w = 2`, the median absolute RGB change over 16 matched portraits was **9.54 levels**. The stronger highlights in column 1 and dark hair edges in column 2 show how much contrast can shift. The asymmetry around the near eye in column 3 and the incomplete glasses frame in column 8 remain visible.

### Repeat the early-guide comparison on fresh noise

![Eight new native 64 px face pairs from the replicated early-guide test](figures/diffusion-20000-autoguide2500-replication.png)

With 64 new inputs, squared Inception MMD again fell, this time from **0.0111 to 0.0081**. Close feature pairs fell from **107 to 82**, with 21 in the real validation group. The number of large iris gaps stayed at three among 47 jointly eligible faces.

For the source test we reserved different starting-noise indices from those shown in the paired grid. The three groups each contain 20 portraits. [Disjoint sample indices](../research-results/resolution64/study/diffusion-20000-autoguide2500-replication-screened-review/source/source-indices.csv)

The preliminary source grid revealed one photograph in Kaggle validation, `data/10736.png`. Its face passed the landmark screen. We removed it before the final comparison. A search for similar training crops used 24 nearest examples in 8 px RGB and 24 separate neighbours in 8 px luminance gradients. All 48 candidates inspected were anime illustrations. This review covers the selected neighbours and the newly flagged validation crop. [Validation exclusion](../research-results/resolution64/study/portrait-crop-audit/non-anime-validation.csv) · [Training review](../research-results/resolution64/study/portrait-crop-audit/photograph-training-neighbours.csv)

### Train a smaller guide

The earlier guide experiments use checkpoints with the same network width. Karras et al. also test guides that are both smaller and trained for fewer image draws. Their ablations compare the two changes separately. The next comparison checks this combination against the later native EDM. We train a 2.49-million-parameter guide with base width 32 and the same denoising objective and screened Kaggle split used in the signed-edge continuation. It sees 24 crops per update for 4,096 updates, or 98,304 draws. The 64 px guide produces the same RGB tensor shape as the 9.93-million-parameter model. [Autoguidance ablations, section 5.1](https://arxiv.org/html/2406.02507v3#S5.SS1)

```bash
python -m scripts.train_anime_diffusion --out "$small_guide" --base 32 --steps 4096 \
  --interval 1024 --batch 24 --lr 2e-4 --warmup 256 --ema-halflife-kimg 5 --ema-rampup .05 \
  --seed 31 --device mps --precision bf16 --reviewed-exclusions "$crop_ledger"
```

The later native EMA can use this network through the existing autoguidance sampler. We compare shared draws for coherent eyelids, occlusions and glasses, using feature coverage to monitor variation. The original wide EMA learned most of its weights before the last four crop exclusions were applied. The guide uses the complete screening ledger from its first batch. [Training configuration](../research-results/resolution64/study/diffusion-edm-guide-base32/config.json) · [Combined crop ledger](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/training-exclusions.csv)

The guide finished 4,096 updates on the Apple GPU in 2,958 recorded seconds. The rows below draw with the guide alone at four checkpoints. The input noise comes from seed `1234`, which stays fixed throughout training. Some eye contours separate as the updates accumulate, while the partly covered eye in column 4 and the mouth in column 8 remain hard to read. [Training log](../research-results/resolution64/study/diffusion-edm-guide-base32/training.csv)

![The same eight input noises drawn by the 32-channel guide at each of its four training checkpoints](figures/diffusion-edm-small-guide-training.png)

#### First guide checkpoint at 1,024 updates

The smaller model had seen 24,576 training draws. Its own samples already place eyes and hair roughly where they belong, with broken edges and few distinct eyelids. We used that checkpoint only to guide the 37,500-update model during sampling. Both arms drew 64 portraits from seed `375031` with 18 Heun steps on CPU. The guided arm used `w = 1.5` at every noise level.

![Screened validation drawings and eight matched portraits with and without the first base-32 guide](figures/diffusion-37500-base32-guide-1024-w15.png)

The median change was **34.47 RGB levels out of 255** across matched portraits. The share of channel values at either byte endpoint rose from **4.01% to 25.10%**. The colour range at a pixel is its largest channel minus its smallest. Averaging the range within each portrait and taking the median across portraits gives **41.20** unassisted and **72.03** guided.

| Measure | Ordinary | Guided, w = 1.5 |
| --- | ---: | ---: |
| Inception MMD² against validation ↓ | 0.0095 | 0.0183 |
| Feature coverage ↑ | 0.891 | 0.563 |
| Close feature pairs | 95 | 51 |
| Frontal shape error, external detector ↓ | 0.0571 | 0.0475 |
| Frontal shape error, separately trained probe ↓ | 0.0293 | 0.0259 |
| Large iris-colour gaps on 54 jointly eligible pairs | 3 | 6 |

In pair 11 the colour shift makes the turned face harder to read. In pair 15 the missing eye structure under the eyeglass shape survives the change. The landmark changes coexist with more visible colour artifacts. The two panels used disjoint generated inputs.

For reproduction, pass the wider EMA `ema-037500.pt` to `scripts.sample_anime_diffusion`. For the guided draw add `--guide "$small_guide/ema-001024.pt" --guidance 1.5`. Use `--seed 375031 --count 64 --steps 18 --device cpu` for both. Run `scripts.compare_anime_diffusion_checkpoints` with `--compare-autoguidance --seed 375051 --features --lowpass-layout --source-both --source-disjoint`, the same five [validation exclusions](../research-results/resolution64/study/diffusion-35000-review/excluded-references.csv), and the seed-29 probe trained for eight epochs as `--secondary-probe`.

#### Reduce the guide weight to 1.15

With the same models, solver and 64 inputs, lowering the correction to `w − 1 = 0.15` brought channel values at the byte endpoints down to **4.81%**. The median RGB change from ordinary sampling fell to **9.04** levels. On the same validation crops, MMD² fell from **0.0095 to 0.0083** and coverage rose from **0.891 to 0.969**. Both measures are estimates on this draw of 64 samples.

![Screened validation drawings and eight matched portraits with the weaker guidance setting](figures/diffusion-37500-base32-guide-1024-w115.png)

In pair 16, the guided portrait has fewer doubled lines around the chin and cheek. The frontal landmark error fell from 0.0571 to 0.0508 with the external detector and from 0.0293 to 0.0285 with the separately trained probe. The smaller correction gives a better feature result on this seed and leaves most of the visible anatomy similar.

Draw the guided arm as above with `--guidance 1.15`. For the independently shuffled anatomy panel, pass `images[24:48]` from each archive and `np.random.default_rng(375057)` to [`blind_pairs`](../../src/portrait_review.py).

#### Train the guide to 2,048 updates

The guide has completed 49,152 training draws, twice the budget of the first snapshot. We hold the original denoiser, seed, solver and `w = 1.15` fixed and change only the guide checkpoint.

![Eight matched native portraits with ordinary Heun and with a smaller guide at two training checkpoints](figures/diffusion-37500-guide-maturity.png)

On the same 64 validation crops, MMD² goes from **0.0083 to 0.0070** between the two guided settings. Coverage moves from **0.969 to 0.938**, and recall moves from **0.453 to 0.391**. The external detector gives a similar median frontal error in the two settings, 0.0508 and 0.0504. The separately trained probe moves from 0.0285 to 0.0298. These estimates describe different changes on one shared draw.

The median paired RGB change between the guided settings is **3.80** levels. In pair 23 the visible eye contour is similar and one drawing reads like a wink. The ambiguous eye under glasses remains in pair 15. Draw these samples as above with `--guide "$small_guide/ema-002048.pt" --guidance 1.15`.

#### Rescale the guided RGB prediction

A strong correction can put different pixels at the same limit. Once two very bright pixels both reach 255, the small difference that drew a highlight or eyelid disappears. Lin et al. adjust classifier-free guidance by bringing the spread of the guided prediction closer to the original prediction. Their method operates on the network output. This pilot applies the same calculation to the clean RGB estimate in our unconditional EDM. [Lin et al., §3.4](https://arxiv.org/html/2305.08891#S3.SS4)

| Authors' example with no rescale | Same prompt and seed, with rescale |
| --- | --- |
| ![Generated zebra with bright colour spills from classifier-free guidance](https://arxiv.org/html/2305.08891v4/images/ablation_cfg_rescale/A_zebra_0.jpg) | ![Generated zebra with the authors' half-strength correction](https://arxiv.org/html/2305.08891v4/images/ablation_cfg_rescale/A_zebra_0.5.jpg) |

*Two images from Figure 6, with φ = 0 and φ = 0.5. They come from Stable Diffusion and illustrate the brightness effect in a different setting. [Original figure](https://arxiv.org/html/2305.08891#S5.F6) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)*

```text
G = D_guide + w × (D_base − D_guide)
scale = std(D_base) / std(G)
rescaled prediction = G × [(1 − φ) + φ × scale]
```

The standard deviations use all channels and pixels of one portrait at the current step. For example, if the base prediction has a spread of 0.45 and the guided one has 0.60, a mix of φ = 0.7 multiplies the guided RGB values by 0.825. At φ = 0 the original guided prediction stays in place. This scalar operates on RGB jointly. It can change brightness and contrast without targeting a particular eye, mouth or hue. [Sampler implementation](../../src/diffusion.py)

The pilot keeps the 37,500-update model, 1,024-update guide, `w = 1.5`, seed `375031` and all 18 Heun steps fixed. Run the sampler as above with `--guidance-rescale .7` for the rescaled arm. Use `--compare-guidance-rescale` to compare it to the unscaled `w = 1.5` draw.

![Eight matched portraits with ordinary sampling, strong guidance and rescaled strong guidance](figures/diffusion-37500-guide-rescale.png)

At `φ = 0.7`, the share of channel values at 0 or 255 drops from **25.10% to 5.03%**. The median per-portrait RGB range stays high at **74.71**, compared with **72.03** before rescaling and **41.20** for ordinary sampling. Rescaling gives the strong guide room for highlights and shadows while keeping its vivid palette. Compared with the unscaled guide, feature coverage rises from **0.563 to 0.641** and MMD² rises from **0.0183 to 0.0262**.

We shuffled pairs from sample indices 24 through 47 with NumPy seed `375071`. Pair 7 reveals hair and cheek outlines on the rescaled side. In pair 1 the rescaled face looks darker and both outputs keep the irregular partly covered eye. The rescaling mostly changes how easy it is to see existing features.

#### Test the completed guide on fresh noise

We draw 64 portraits at seed `375081` with the 37,500-update EMA, then repeat the draws with the 4,096-update guide and `w = 1.15`. All samples use 18 CPU Heun steps. The median paired RGB change is **4.97** levels. This seed differs from the one used to choose the weaker guidance setting.

![Eight new matched portraits drawn with and without the completed guide, below held-out anime drawings](figures/diffusion-37500-final-guide-fresh.png)

| Measure | Ordinary | Guided |
| --- | ---: | ---: |
| Inception MMD² against validation ↓ | 0.0069 | 0.0034 |
| Feature recall ↑ | 0.563 | 0.641 |
| Feature coverage ↑ | 0.891 | 0.891 |
| Close feature pairs | 39 | 34 |
| Large iris-colour gaps on 49 jointly eligible pairs | 5 | 5 |

Both pick the guided version of pair 11, where the partly covered eye is easier to read. The detector's frontal geometry error changes from 0.0497 to 0.0492. The separately trained probe reports 0.0264 and 0.0258, respectively.

![Pairs 11, 13, 19 and 23 in order, highlighting changes around the eyes and mouth](figures/diffusion-37500-final-guide-detail.png)

*The guide changes the eye and mouth contours differently across the four matched portraits.*

To reproduce, use `--seed 375081` for both draws and `--guide "$small_guide/ema-004096.pt" --guidance 1.15` for the guided arm. In the paired review use `--compare-autoguidance --seed 375082 --features --lowpass-layout --source-both --source-disjoint` with the same five validation exclusions and independent probe.

#### Try the same guide at 40,000 updates

We keep the guide at 4,096 updates and `w = 1.15`, and switch the main model to its 40,000-update EMA. The ordinary and guided rows use the same 64 inputs from seed `400031`. Their median paired RGB change is **4.99** levels.

![Eight matched portraits with the 40,000-update model and the completed guide, below held-out faces](figures/diffusion-40000-final-guide.png)

Squared Inception MMD falls from **0.0145 to 0.0092** on this validation draw. Feature coverage rises from **0.906 to 0.922** and recall falls from **0.516 to 0.469**. The external detector's frontal shape error drops from **0.0545 to 0.0498**, and the separately trained probe measures a smaller drop from **0.0291 to 0.0278**. Large eye-opening gaps stay at six among 51 jointly eligible pairs.

The frames and hair patterns in pairs 11 and 14 remain close. The change in MMD repeats at both parent checkpoints. 

![Four relabelled native pairs enlarged sixfold to show eyelids, rims and mouths](figures/diffusion-40000-final-guide-zoom.png)

*A second, targeted read of pairs 3, 11, 14 and 18 from the same batch. The third pair still has a dark line across the cheek and an indistinct mouth on both sides. These four examples reuse the first review's images and expose specific contour defects. *

Use `ema-040000.pt` with the same guide, draw seed `400031` and review seed `400037`. The feature comparison is paired within that review. The separate 37,500-versus-40,000 checkpoint comparison uses a different set of validation draws.

### Let the denoiser cross-check its own attention

An eye, a cheek and an eyeglass frame may each look plausible in isolation. They still need to fit the same face. In the 8 × 8 bottleneck, self-attention lets one position read value features from the rest of the portrait. Perturbed-Attention Guidance (PAG) turns off that exchange in a second pass through the same weights. The two predictions tell us how much the selected attention block changes the denoising direction. Ahn et al. found a gain in precision and a drop in recall on unconditional 256 px ImageNet. Our 64 px portraits use a different model, dataset and solver. [Ahn et al., §4 and Table 1](https://arxiv.org/html/2403.17377v1#S4)

![Ahn et al. compare classifier-free guidance and guidance using an identity attention matrix](figures/ahn-perturbed-attention.png)

*Figure 4 from Ahn et al. The right branch sends each position its own value directly. [Original figure](https://arxiv.org/html/2403.17377v1#S4.F4) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0)*

```text
ordinary attention  = softmax(QKᵀ / √d) V
perturbed attention = I V = V
guided EDM estimate = D(x, σ) + s × [D(x, σ) − D_identity(x, σ)]
```

For example, if the ordinary RGB estimate is 0.5 and the estimate with identity attention is 0.3 at one pixel, `s = 1` gives `0.5 + (0.5 − 0.3) = 0.7`. The sampler uses `(x − D) / σ` to turn the clean estimate into a derivative. Since that expression is affine in `D` at fixed `x` and `σ`, the same guidance formula applies to the derivative. The block retains its value projection, output projection and residual. The implementation agrees with explicit diagonal masking, and setting `s = 0` returns identical pixels in the smoke test. [Identity-attention code](../../src/diffusion_guidance.py)

The pilot uses the 25,000-update EMA and the same 64 starting noises in both arms. The attention change acts only at `0.25 ≤ σ ≤ 8`, which adds 12 denoiser calls to the 35 calls of the ordinary 18-step Heun solver. The interval focuses the extra prediction on the period when the face layout is developing. We compare eye and whole-face measurements, feature distribution and visual preferences separately.

To choose a second site, we perturbed each attention block individually on eight previously generated faces with fresh noise at `σ = 0.3, 1, 3, 8`. At `σ = 3`, the predicted clean image changed by a mean of **0.010 RGB levels** for the bottleneck and **10.157** for the last regular decoder attention at 16 px. The probe uses seed `259033` and the first eight portraits of the earlier `253031` draw, outside the sample batch used to evaluate guidance. We test the decoder with strength `s = 0.25`, one quarter of the bottleneck setting, on the same 64 starting noises as the control. [Block-by-block probe](../research-results/resolution64/study/diffusion-25000-pag-review/attention-probe.csv)

The bottleneck changed a median of **0.026 RGB levels** in the finished portraits. The same 55 inputs passed the eye gate in both arms, with four large iris gaps and five large aperture gaps in each. The decoder changed a median of **5.40 RGB levels**. Among 54 jointly eligible inputs, large iris gaps fell from **four to two** and aperture gaps from **five to two**. Near-frontal shape error moved from 0.0513 to 0.0517. Among eight visible turned faces in each arm, the median moved from 0.0624 to 0.0580. These thresholds report few crossings in a small pilot. [Bottleneck examples](figures/diffusion-25000-pag-middle.png) · [Bottleneck eye checks](../research-results/resolution64/study/diffusion-25000-pag-review/eye-crossings.csv) · [Decoder eye checks](../research-results/resolution64/study/diffusion-25000-pag-decoder-review/eye-crossings.csv) · [Pose measurements](../research-results/resolution64/study/diffusion-25000-pag-decoder-review/anatomy.csv)

![Eight held-out reference faces and eight matched anime portrait draws with baseline and decoder guidance](figures/diffusion-25000-pag-decoder.png)

The third guided portrait loses a stray dark line near the nose. Other differences are often small shifts in contrast or expression. Squared MMD rose from **0.0089 to 0.0127**, while close feature pairs rose from **96 to 137**, with 21 in the validation group. They identified seven of 11 previously unseen validation drawings as real. The summary excludes nine references seen earlier.

![Eight new matched portraits in the decoder guidance replication](figures/diffusion-25000-pag-replication.png)

On 64 fresh inputs, the median change was **5.20 RGB levels**. Among 52 jointly eligible faces, iris flags moved from one to zero, and aperture flags stayed at three. The near-frontal median shape error fell from **0.0576 to 0.0533**, with **0.0340** in the held-out group. Other-angle errors moved from 0.0750 to 0.0710 on 11 faces per arm, with 0.0506 on 10 held-out faces. Squared MMD again rose, from **0.0073 to 0.0096**. Close feature pairs rose from **62 to 99**. [Replication eye checks](../research-results/resolution64/study/diffusion-25000-pag-replication-review/eye-crossings.csv) · [Face shape by pose](../research-results/resolution64/study/diffusion-25000-pag-replication-review/anatomy.csv) · [Feature metrics](../research-results/resolution64/study/diffusion-25000-pag-replication-review/features.csv)

Across both panels, there were nine guided preferences, two ordinary preferences and 85 ties in 96 decisions. The local gains and increased repetition support keeping attention guidance as an option and ordinary Heun as the default for comparing checkpoints.

We also tested using guidance as a fallback on the fresh batch. Replace a portrait only when both versions pass the near-frontal, open-eye gate, the guided portrait clears every flag, and the pose proxy shifts by at most 0.1. One of 64 inputs met those conditions. The eye metric improved by design. A blind look at the replacement found both drawings plausible and tied them. This batch gives little visual evidence for adding a fallback. [Gate measurements](../research-results/resolution64/study/diffusion-25000-pag-adaptive-pilot/gate.csv) · [The replaced pair](figures/diffusion-25000-pag-adaptive.png)

### Smooth the attention queries

Perturbed-Attention Guidance removes the exchange between positions in one attention block. Smoothed Energy Guidance (SEG) keeps the keys, the values and the exchange between positions. It gives nearby positions more similar queries in an auxiliary pass. Think of two places along a glasses rim that disagree about which distant features to read. Smoothing tells both positions to look in more similar places. The ordinary denoiser then supplies the correction to that smoother estimate. [Hong, section 3.3 and Proposition 3.1](https://arxiv.org/html/2408.00760v2#S3.SS3)

![The SEG paper shows original attention and attention with spatially blurred query vectors](figures/hong-seg-pipeline.png)

*Figure 7 from Susung Hong, resized for this guide. The middle diagram shows the auxiliary attention pass. The right diagram shows how the sampler combines its prediction with the original one. [Original figure](https://arxiv.org/html/2408.00760v2#A4.F7) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)*

```text
ordinary logits = Q Kᵀ / √d
smoothed logits = (B Q) Kᵀ / √d = B (Q Kᵀ / √d)
guided estimate = D(x, σ) + (γ − 1) × [D(x, σ) − D_blur(x, σ)]
```

Q contains the query vectors, K the key vectors, and B averages query positions. The two expressions for smoothed logits are equal because B is a linear map acting on the query positions. With two scalar queries 1 and 3, the global mean gives both query positions the value 2. A scalar key of 4 then receives an unscaled logit of 8 at each position, from 4 and 12 originally. We tested this equivalence with synthetic tensors and checked both guide variants on the Apple GPU. [Attention implementation](../../src/diffusion_guidance.py)

The experiment keeps the 30,000-update EMA, 64 starting noises, and 18-step Heun schedule fixed. For the auxiliary pass we smooth only the last 16 × 16 decoder attention. We compare a Gaussian width of one token with the spatial-mean limit. Both arms use `γ = 2` at EDM noise levels `0.25 ≤ σ ≤ 8`. Blur width controls the attention operation in token coordinates. EDM noise level controls when the operation appears in the solver.

![Eight matched noises drawn using ordinary Heun, one-token query blur and spatial-mean queries](figures/diffusion-30000-seg.png)

| Setting | Inception MMD² | Recall | Coverage | Close feature pairs | High-band luminance power |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real validation | | | | 21 | 9.29% |
| Ordinary Heun | 0.0085 | 0.391 | 0.984 | 90 | 9.36% |
| One-token blur | 0.0085 | 0.453 | 0.859 | 50 | 9.27% |
| Spatial mean | 0.0163 | 0.516 | 0.719 | 50 | 8.01% |

Both guidance settings produced fewer very close feature pairs. They also lowered coverage. Recall asks whether held-out drawings fall inside neighbourhoods set by generated portraits. Coverage asks how many held-out drawings have a generated portrait inside their own neighbourhood. The spatial mean changed individual portraits substantially. Its median RGB change was **24.43** levels per pixel, and the mean gap between the strongest and weakest RGB channels rose from **45.75 to 66.68** levels. The luminance power in the 0.25 to 0.50 cycles-per-pixel band fell by **1.35 percentage points**, with a 95% bootstrap interval from **−1.66 to −1.04**. The brighter palette accompanied a loss of fine luminance detail on this draw. [Pixel readings](../research-results/resolution64/study/diffusion-30000-seg/pixel-summary.csv) · [Luminance spectrum](figures/diffusion-30000-seg-spatial-mean-spectrum.png) · [Paired luminance differences](../research-results/resolution64/study/diffusion-30000-seg/spatial-mean/paired-detail-difference.csv)

Among 50 jointly eligible pairs in each comparison, large iris-colour gaps went from zero to four with one-token blur and from zero to eight with the spatial mean. Large eye-opening differences fell from four to two and from five to three respectively. The two comparisons have slightly different eligibility sets. The median whole-face error for near-frontal views changed from **0.0511** to **0.0520** and **0.0530**. [One-token eye checks](../research-results/resolution64/study/diffusion-30000-seg/width-1/eye-crossings.csv) · [Spatial-mean eye checks](../research-results/resolution64/study/diffusion-30000-seg/spatial-mean/eye-crossings.csv) · [One-token features](../research-results/resolution64/study/diffusion-30000-seg/width-1/features.csv) · [Spatial-mean features](../research-results/resolution64/study/diffusion-30000-seg/spatial-mean/features.csv)

On the spatial mean their counts were **21 and 10**, which shows how differently they applied the credibility threshold to the brighter images. Its heavy colour and dark eye area make the lids and pupils hard to follow. For this experiment we keep ordinary Heun as the quality reference.

## Give small facial features more weight during training

An eyelid can occupy a few pixels in a 64 × 64 drawing. Its reconstruction error contributes to the same pixel average as the background. Kligvasser et al. weighted eye and mouth landmarks for video face reenactment, and Wang et al. studied a heatmap-guided denoising loss for text-to-face generation. Our pilot uses the 28 annotated anime landmarks to weight the loss in an unconditional model. Each weight map follows the eyes, brow, nose, mouth and outline of the specific training portrait, including its pose and expression. [Anchored Diffusion, §4.1](https://openaccess.thecvf.com/content/WACV2025/papers/Kligvasser_Anchored_Diffusion_for_Video_Face_Reenactment_WACV_2025_paper.pdf) · [Wang et al., heatmap-guided denoising](https://doi.org/10.1016/j.imavis.2025.105545)

![Three screened anime validation drawings at distinct orientations, with their annotated points and corresponding spatial loss weights](figures/diffusion-landmark-loss.png)

*The maximum of the 28 Gaussian heatmaps gives a map `h` between 0 and 1. Each yellow point in the first row is a landmark associated with the [anime-face annotation format](https://github.com/hysts/anime-face-detector#anime-face-detector). The second row shows the resulting relative weights. Validation images are from [Soumik Rakshit's Anime Faces](https://www.kaggle.com/datasets/soumikrakshit/anime-faces).*

For a pixel `u`, define `a(u) = [1 + 3h(u)] / [1 + 3 mean(h)]`. For example, with `mean(h) = 0.1`, a pixel where `h = 1` gets weight `3.08` and a pixel where `h = 0` gets `0.77`. The average of `a` over the image is 1. Inside `0.08 ≤ σ ≤ 0.5`, multiply the squared RGB error in the EDM loss by `a(u)`. Outside that interval every pixel has weight 1.

There is a reason to limit the weighting. With noisy observation `z`, ordinary squared error is minimised by `E[x(u) | z]`. With a weight that depends on the clean drawing `x`, the minimiser is `E[a(u, x) x(u) | z] / E[a(u, x) | z]`. This follows by differentiating the expected weighted squared error with respect to the predicted pixel and setting the derivative to zero. At high noise, multiple plausible locations for an eye can lead to different weights for the same pixel. The pilot keeps the original EDM target at those noise levels and checks ordinary denoising error on held-out drawings.

Both continuations start from the same 12,500-update EMA, with a fresh optimiser, a batch of eight, 640 updates and identical streams for training images, flips, dropout and noise. We measure absolute RGB error on 96 held-out drawings at three noise levels, inside and outside the landmark regions. The generation comparison uses 128 identical fresh noise inputs per arm and a separate review of 24 shuffled pairs. The detector-based counts include only near-frontal pairs with both eyes confidently open. [Trainer](../../scripts/train_anime_diffusion.py) · [Evaluation](../../scripts/evaluate_anime_faceweight.py)

![Paired absolute RGB errors from the weighted continuation compared with the uniform continuation and the original EMA](figures/diffusion-faceweight-heldout.png)

Near landmarks, the weighted continuation reduced held-out RGB mean absolute error by **0.009 levels out of 255** at each of `σ = 0.2` and `σ = 0.5` relative to the uniform continuation. Its full-image error was slightly higher at both noise levels. The original EMA still had the lowest mean error at all three noise levels, both near the landmarks and across the full image. The bars show percentile intervals from 10,000 resamples of the 96 paired validation drawings. They reflect uncertainty across the drawings in this experiment. [Error by noise and region](../research-results/resolution64/study/diffusion-12500-faceweight/denoising-summary.csv) · [Paired differences](../research-results/resolution64/study/diffusion-12500-faceweight/paired-denoising-effects.csv)

![Eight draws from the original 12.5k EMA and its uniform and landmark-weighted continuations at the same starting noise](figures/diffusion-faceweight-portraits.png)

The two continuations differed by a median of **0.695 RGB levels** across all 128 paired portraits. Each moved about **8.84 levels** from the original EMA over the first 24 seeds. Across 110 portraits where both continuations passed the eye gate, one colour gap crossed into the acceptable range and one crossed in the other direction. The aperture flags stayed the same.

Whole-face landmark error for near-frontal portraits moved from **0.0609 to 0.0607**, compared with **0.0358** for the held-out drawings. The other-angle medians are based on 12 and 11 generated portraits, so this pilot gives little evidence about turned faces. Hair can still break across the eyes and jaw lines often merge into the neck. This 640-update loss change produced a small local error difference with no visible benefit in the paired review. [Pose-stratified geometry](../research-results/resolution64/study/diffusion-12500-faceweight/geometry-summary.csv)

## Can a second look catch mismatched eyes?

The best-of-four sampler uses image features to choose a drawing and gives less weight to proposals that resemble earlier choices. Its image score is based on the ratio of a real example's neighbourhood radius to the distance from a new drawing to that example. A good score can coexist with a broken eye outline. We test a second check after the original selection. [Individual realism scores, Kynkäänniemi et al., §5](https://arxiv.org/html/1904.06991v3#S5)

Take the original winner in each quartet. If both eyes are confidently visible and open, the estimated pose is near frontal and either eye gap is large, examine the other three drawings. An alternative needs the same eligibility, both gaps below the respective thresholds, at least 90% of the winner's general score and at most as many close neighbours in the current selection. This keeps portraits with winks, occlusion or other poses outside the replacement rule. It also preserves the number of choices in the measured near-frontal, open-eye class.

Let `S` be the current set of choices with the old winner removed, and `s₀` the feature similarity threshold. The neighbour count of an alternative `y` is `N(y) = Σ[z ∈ S] 1[cos(e(y), e(z)) > s₀]`. A change from `x` to `y` affects only the pairs that include that choice. Requiring `N(y) ≤ N(x)` therefore keeps the total count of close pairs from increasing under the selection features. We also measure coverage and close pairs in a separate Inception representation. [Selection code](../../scripts/select_anime_diffusion_portraits.py)

For an initial check we reuse the 256 raw portraits from the 10,000-update EMA. We then freeze the rule and apply it to 256 new portraits from the 12,500-update EMA. We count the eye flags across all 64 selected portraits per group and inspect a shuffled subset of the changes. A lower flag count follows directly from the rule. The visual check asks whether the replacements read as better drawings as a whole. A colour-gap flag can also mark deliberate heterochromia or a detector error.

The 10,000-update pilot changed 21 of 64 choices. Both groups contained 57 eligible drawings. The number with at least one large gap fell from **30 to 9**. The observations describe changed pairs from this pilot. Each replacement is a different draw from the same quartet, so both character design and anatomy can influence preferences.

![Eight changed quartets with the original selected portrait on top and the eye-screen alternative below](figures/diffusion-10000-eye-selection.png)

*The first eight changed quartets in selection order. Each column compares two existing drawings from a single quartet.*

Close pairs fell from **58 to 25** in the ranker's representation, and from **108 to 86** in Inception features. Inception coverage went from **0.859 to 0.844**. The results support keeping both a repetition and a coverage check when selecting outputs. [Ranker pairs](../research-results/resolution64/study/diffusion-10000-eye-selection/ranker-repetition.csv) · [Inception metrics](../research-results/resolution64/study/diffusion-10000-eye-selection/metrics.csv)

The fresh 12,500-update run changed 15 of 64 choices and lowered the number of large gaps from **23 to 8** among 60 eligible portraits in both groups. Close pairs decreased from **121 to 99** in Inception features, with coverage moving from **0.859 to 0.844**.

![Eight changed quartets on the new seed, with the score-and-diversity choice above and the eye-screen choice below](figures/diffusion-12500-eye-selection.png)

Each generated group used a separate random half of the quartets. The third group contained held-out real drawings. Some chosen portraits also appeared in the separate preference panel. Correct source decisions were as follows.

The eye screen is a targeted selection rule with mixed evidence for improving realism across a whole batch. Both generated groups still have more Inception close pairs than the real reference, which had 21. The real reference itself includes a visually similar blonde pair (tiles 7 and 33) with a difference-hash distance of four.

### Repeat the eye screen on fresh 15,000-update portraits

We drew 256 new portraits at the 15,000-update checkpoint. The same rule changed **13 of 64** choices. Both sets contained 59 eligible portraits, and the count with a large iris colour or aperture gap fell from **23 to 10**. The portraits can vary in character, expression and style within each quartet.

![The first eight quartets from the 15,000-update replication and the portrait chosen by each of four rules](figures/diffusion-15000-selection.png)

The screen reduced close Inception pairs from **231 to 176** and increased coverage from **0.906 to 0.938**. Inception precision fell from **0.891 to 0.859**. The validation drawings had **21** close pairs, so the generated set still repeats similar drawings more often. We detected zero exact RGB or close dHash matches to training in either group. [Feature measures](../research-results/resolution64/study/diffusion-15000-eye-selection/metrics.csv) · [Training neighbour checks](../research-results/resolution64/study/diffusion-15000-eye-selection/training-neighbour-summary.csv)

Both generated groups came from disjoint quartets.

## Learn to compare the two eyes

The earlier discriminator checks showed that a whole-portrait score can respond to line contrast and still accept strange eyes. Each drawing supplies two crops at the same scale in the eye-to-eye coordinate system. We reverse one crop horizontally so the inner corners occupy the same side. The same convolutional network reads both crops. This follows the shared encoder idea in Siamese networks. [Bromley et al. on shared-feature comparison](https://papers.nips.cc/paper/1993/hash/288cc0ff022877bd3df94bc9360b9c5d-Abstract.html)

We make two local versions of each crop, with taller and narrower openings. The two consistent examples pair taller with taller or narrower with narrower. The two mismatched examples pair taller with narrower in both orders. Every individual patch occurs in one example of each class. Their matching scores have a useful algebraic check.

```text
separate(l, r) = (s(l) + s(r)) / 2
paired(l, r)   = separate(l, r) + g(|encoder(l) − encoder(r)|)

For separate scores:
    score(tall, tall) + score(narrow, narrow)
  = score(tall, narrow) + score(narrow, tall)
```

Here the two instances of "tall" refer to the original left and right eyes of the same drawing. The extra term can use differences between the crops. Training uses open, approximately frontal eyes from the original training split. The synthetic test uses the original test split and includes a weaker deformation range. For actual generated portraits, we measure eligibility with the published landmark detector. A low joint score can trigger a new choice within a fixed group of four draws. The threshold is the fifth percentile on eligible, untouched validation portraits. Draws outside the pose, aperture or confidence gates keep the original choice. [Eye crops and scoring](../../src/eye_pair_judge.py) · [Training and evaluation script](../../scripts/study_anime_eye_pairs.py)

![Aligned held-out eye pairs resized with matching and mismatched local vertical warps](figures/diffusion-27500-eye-pair-edits.png)

The 512 held-out drawings each supplied all four combinations. With weaker warps, ROC-AUC was **0.501** for the independent-eye score and **0.939** for the joint score. With training-strength warps it was **0.501** and **0.989**. The joint score ranked the two matched combinations higher on average in **496 of 512** weak-warp cases. This is evidence for detecting the specific mismatch when the same individual crops appear in both classes. [Synthetic test](../research-results/resolution64/study/diffusion-27500-eye-judge/synthetic-test.csv)

### Does it help on generated faces?

The 27,500-update checkpoint drew 256 portraits in 64 fixed groups of four. Each column shows an independent alternative from the same group. For example, the fourth choice has two cleaner irises and a different expression. The eighth original already has clean contours. A higher eye score can change an entire character even when the first choice looked plausible. [Selection log](../research-results/resolution64/study/diffusion-27500-eye-judge/choices.csv)

![Eight changed choices with the ordinary draws above and paired-eye choices below](figures/diffusion-27500-eye-judge-selection.png)

The alternative reads more clearly, though the face and expression also changed. A partly hidden eye and an intentional-looking wink were acceptable in other pairs.

Among the 55 eligible choices in each set, large iris-colour gaps fell from **2 to 1** and large eye-opening gaps increased from **6 to 8**. Squared Inception MMD increased from **0.0104 to 0.0124** and feature-close pairs increased from **136 to 156**. Recall improved from **0.375 to 0.469**, while coverage fell from **0.938 to 0.906**. Neither draw had exact train RGB matches or close train hashes. The learned score reliably separates our artificial edits. Its results on generated portraits favour keeping the ordinary draws as the quality reference and measuring natural eye failures separately. [Eye checks](../research-results/resolution64/study/diffusion-27500-eye-judge/eye-checks.csv) · [Feature metrics](../research-results/resolution64/study/diffusion-27500-eye-judge/features.csv) · [Close pairs](../research-results/resolution64/study/diffusion-27500-eye-judge/repetition.csv) · [Training neighbours](../research-results/resolution64/study/diffusion-27500-eye-judge/training-neighbour-summary.csv)

## Give the denoiser a pose to follow

The landmark-weighted loss changed how much an error cost during training. In this pilot the 28 face landmarks become a condition at generation time. The denoiser sees a spatial guide for the eyes, mouth, nose and outline as it draws the portrait from noise. ControlNet also uses zero-initialised convolutions to add spatial information to a pretrained generator. The small pilot fine-tunes the U-Net from 15,000 updates and uses the existing zero-initialised input projection. [Zhang, Rao and Agrawala, ControlNet](https://arxiv.org/abs/2302.05543) · [Wang et al., landmark conditioning](https://doi.org/10.1016/j.imavis.2025.105545)

For landmark `pₖ` and pixel centre `u` in normalised coordinates, the corresponding channel is `Hₖ(u) = exp(−‖u − pₖ‖² / (2 × 0.0625²))`. The heatmap standard deviation is 2 pixels. The first feature map receives `Conv(c_in z) + W H`, where `z` is the noisy RGB image and `W` starts with zero weights. We verified that the new denoiser gives exactly the original prediction at initialisation. Each training example uses its own landmarks, with small position jitter and a 25% chance of dropping the guide. Horizontal flips swap the left and right landmark identities.

The generation test selects 24 held-out guides by their image-space pose ratio, with eight turned toward each side and eight near the centre. The generator receives coordinates and a fresh noise tensor. We draw matched portraits from the original checkpoint, the continuation with its guide withheld, and the same continuation with either the actual or reflected guide. This shows whether a change in the requested head orientation can change the output at fixed noise. We compare whole-face point error and inspect the drawings for linework, natural expressions and texture. The point prediction confidence and the pose ratio stay separate from the visual review. [Pilot code](../../scripts/train_anime_landmark_diffusion.py)

![Landmark heatmaps and four draws per input from identical starting noise, including actual and reflected guides](figures/diffusion-15000-landmark-guide.png)

*The three leftmost and three rightmost guides represent opposing turns. The middle two are near frontal. All portrait rows show model outputs.*

The continuation ran for 640 updates. On 96 held-out drawings, a matching guide had its largest effect at `σ = 3`. Mean absolute RGB error was 28.43 with the guide withheld, 28.39 with a different drawing's guide, and 28.27 with the matching guide, on a 0–255 scale. The original EMA scored 27.76. The validation draw excludes the four manually confirmed non-faces. This fine-tune had already started before the crop audit, so it used the earlier training list. [Measured denoising error](../research-results/resolution64/study/diffusion-15000-landmark-guided/denoising.csv) · [Reviewed exclusions](../research-results/resolution64/study/portrait-crop-audit/exclusions.csv)

On the 22 draws with confident detections in all three matched conditions, the median mean landmark error was **4.99 px** for the original, **5.70 px** with the guide withheld, and **5.39 px** with it supplied. In the 14 confidently measured turned pairs, reflecting the guide changed the requested image-space pose ratio by a median of **0.480** and the generated ratio by **0.009**. Five changes followed the requested direction, and thirteen portraits stayed on the same side. The original remains the comparison for further structure experiments.

### Turn up the same guide

Classifier-free guidance compares two predictions about the same noisy drawing. For a guided prediction `D_H` and an unguided prediction `D_∅`, we use `D_∅ + w(D_H − D_∅)`. At `w = 1` this gives the ordinary guided prediction. At `w = 4` the denoiser follows four times the correction associated with the landmarks. We applied that weight only between `σ = 0.5` and `σ = 4`, using the same inputs and model weights as above. [Ho and Salimans, classifier-free guidance](https://arxiv.org/abs/2207.12598) · [Kynkäänniemi et al., guidance intervals](https://arxiv.org/abs/2404.07724)

![Original draw, ordinary landmark guides and amplified landmark guides for the same eight inputs](figures/diffusion-15000-amplified-guide.png)

The median pose shift rose from **0.009 to 0.016** on the same 14 pairs. Six changes followed the requested direction and all fourteen portraits kept the same pose side. The stronger condition moved some details in the eyes, hair and clothes while exerting little control over the face turn. The visual panel illustrates the result with fixed inputs. [Matched pose shifts](../research-results/resolution64/study/diffusion-15000-landmark-guided/amplified-pose-summary.csv)

### Change when the guide pushes

The stronger guide ran during the middle of sampling. By that stage a rough face may already have formed. Kynkäänniemi et al. varied the upper end of the guidance interval in the same landscape prompt and changed the overall layout. We replay the same face experiment and move only the amplification window to `4 ≤ σ ≤ 80`. The observed effects in the landscape motivate testing an earlier push. Our U-Net, dataset and condition differ from those in the paper, so the pose response needs its own measurement. [Guidance interval ablation, Figure 8](https://arxiv.org/html/2404.07724v2)

![Across five versions of the same landscape, the authors vary the upper boundary of the guidance interval](https://arxiv.org/html/2404.07724v2/figures/sdxl/qualitative-results/sdxl-icfg_10_25-p008-s15-g16-a0_6_10_12_18.jpg)

*Top panel of Figure 8 by Kynkäänniemi et al. A lower upper boundary leaves more of the earliest steps without extra guidance. Observe how the bridge, buildings and pond change.*

The replay reproduced the unamplified samples bit for bit. On the same 14 confidently measured, turned pairs, the median pose shift was **0.013** with early amplification and **0.016** with middle amplification, against **0.480** requested. Early amplification followed the requested direction in 7 of 14 pairs, and 12 kept the same pose side. Some colours and contours change visibly in the final two rows. The landmarks remain a weak steering signal for whole-face orientation in this checkpoint. [Guidance window comparison](../research-results/resolution64/study/diffusion-15000-landmark-guided/guidance-window-summary.csv)

![The same eight noise inputs with the fourfold landmark correction applied early in the final two rows](figures/diffusion-15000-early-guide.png)

### Put the guide where the layout forms

An eye corner needs fine detail, while the placement of both eyes relative to the chin depends on the whole face. A 64 × 64 map retains the location of each landmark peak. An 8 × 8 map carries the arrangement of the peaks across larger regions. The follow-up introduces the guide at four encoder scales, with the original denoiser frozen, following the idea in T2I-Adapter. [Mou et al., architecture diagram and equations 3–4](https://arxiv.org/pdf/2302.08453#page=4)

At each scale `s`, the model adds `Aₛ(poolₛ(H))` to the encoder features at that scale. Pooling averages the guide pixels in each region. The last projection in each adapter starts at zero. We verified that the predictions match the original exactly at initialisation, that all projections receive gradients, and that applying no guide or an all-zero guide still gives the original prediction after an optimiser step.

The pilot trains 133,632 adapter parameters. It samples `log σ` from a normal distribution centred at 0.2 with standard deviation 0.9. Compared with the original EDM settings, the median noise moves from 0.30 to 1.22 and the expected share of examples with `σ ≥ 4` rises from 1.6% to 9.4%. These percentages are areas under the two normal curves to the right of `log 4`. The adapter sees more examples where the guide could supply layout information that is hidden by noise. This run uses the reviewed exclusions during both training and validation. [EDM, Table 1 and Figure 5a](https://proceedings.neurips.cc/paper_files/paper/2022/file/a98846e9d9cc01cfb87eb694d946ce6b-Paper-Conference.pdf) · [Adapter implementation](../../src/diffusion.py) · [Training code](../../scripts/train_anime_landmark_diffusion.py)

![The same eight starting tensors and guides with the four-scale adapter, including mirrored guides](figures/diffusion-15000-multiscale-adapter.png)

The original and withheld-guide rows are identical. The other rows show the same starting noise with direct or reflected guides. Look at the change in head turn in columns 1, 2 and 6. The trained adapter leaves all 335 original model state tensors unchanged.

On 96 screened validation drawings at `σ = 3`, mean absolute RGB error was **27.52** with the matching guide, **28.09** with no guide and **28.81** with a guide from another drawing. On the same 23 generated draws with confident fits in all three models, median landmark error was **5.58 px** for the original EMA, **4.89 px** for the replayed stem-only guide and **2.58 px** for the four-scale adapter. The three arms use the same target points and starting noise. [Denoising results](../research-results/resolution64/study/diffusion-15000-landmark-adapter/denoising.csv) · [Matched point error](../research-results/resolution64/study/diffusion-15000-landmark-adapter/geometry-summary.csv)

In the 15 confidently measured turned pairs, the mirrored target changes the image-space pose ratio by **0.484** at the median. The stem-only version shifted by **0.008**. The multiscale version shifted by **0.296** and moved in the requested direction in **14 of 15** cases. Four faces kept the same orientation side. The comparison changes placement, training noise, update budget and which weights were trainable together. It establishes that the multiscale training recipe gives more control on this set.

### Sample new faces from training poses

We draw 64 independent starting tensors and 64 distinct guides from the screened training split. Each guide supplies 28 pairs of coordinates. The sampler builds colour and texture from the starting noise. We also use those tensors with the original unconditional EMA. The comparison uses a separate validation reference. [Guide provenance](../research-results/resolution64/study/diffusion-15000-landmark-adapter-fresh/training-guides.csv)

![Eight fresh draws with the original EMA and the four-scale landmark adapter at fixed initial noise](figures/diffusion-15000-adapter-fresh.png)

The median near-frontal shape error fell from **0.0567 to 0.0489**, with **0.0332** for the real reference. The adapter improved the measured layout with a small preference margin on this set.

The 49 jointly eligible portraits include **13** large iris colour gaps in the original and **18** in the adapter. Close Inception pairs increased from **137 to 243**, compared with **21** in the real reference. Coverage rose from 0.828 to 0.875, and squared MMD rose from 0.0155 to 0.0197. Both groups had zero exact or close dHash training matches. The next run lets the sampler draw four different faces per guide. The eye screen can then choose among candidates given the same requested pose. [Paired eye changes](../research-results/resolution64/study/diffusion-15000-landmark-adapter-fresh/eye-crossings.csv) · [Feature metrics](../research-results/resolution64/study/diffusion-15000-landmark-adapter-fresh/features.csv) · [Close pairs](../research-results/resolution64/study/diffusion-15000-landmark-adapter-fresh/repetition.csv) · [Training neighbours](../research-results/resolution64/study/diffusion-15000-landmark-adapter-fresh/training-neighbour-summary.csv)

### Set the pose and release the guide

The same landmarks can be used while the broad layout forms and released while the last details are drawn. We replace the always-guided prediction with `D₀ + 1[σ ≥ 0.6] × (D_H − D₀)`, where `D₀` is the original denoiser and `D_H` adds the landmark maps. At each solver call, the sampler uses one prediction. The primary comparison holds the 64 starting tensors, 64 pose guides, 18 solver steps and model weights fixed. Figure 8 in the guidance-interval paper illustrates how adjusting the lower noise boundary can leave many details intact in another model. Here we measure the effect on face pose, eye linework and repeated portraits. [Kynkäänniemi et al., Figure 8](https://arxiv.org/html/2404.07724v2)

![Eight paired draws with the pose guide throughout sampling and with the guide released below sigma 0.6](figures/diffusion-15000-adapter-early.png)

Both versions had 19 large iris colour gaps among the 59 jointly eligible faces. On the ten matched turned guides, median error in the image-space pose ratio rose from **0.078 to 0.165**. Coverage rose from 0.875 to 0.922 and close pairs fell from 243 to 233. Removing the guide late yields a small feature-space improvement with weaker control and essentially the same appearance on this draw.

### Keep the adapter and continue the base

The 17,500-update base drew fewer large iris colour gaps than the 15,000-update base on matched inputs. The four-scale adapter was trained with the earlier base frozen. We attach the same trained projections to the later EMA and reuse the same guidance and starting noises. Mou et al. show that some adapters can be reused on diffusion models fine-tuned from the same starting model. Here that motivates a test on two checkpoints from one training stream. [T2I-Adapter, Section 4.3.3](https://arxiv.org/pdf/2302.08453#page=7)

![Eight paired draws with the same trained adapter on the 15,000-update and 17,500-update base checkpoints](figures/diffusion-17500-landmark-transfer.png)

On the **58 jointly eligible** portraits, large iris colour gaps fell from **19 to 2**. Eighteen crossed below the threshold and one crossed above. With both bases, nine of the ten confidently measured turned guides produced the requested side. Median pose error for those guides rose from 0.078 to 0.132, while median point error across all 64 portraits was 2.34 and 2.35 pixels. Close Inception pairs fell from 243 to 218, with 21 among the real references.

On 64 fresh inputs we compare the 17,500-update base itself with the same base plus its adapted projections. Among 54 jointly eligible inputs the count of large iris gaps was **5 and 4**. The adapter drew the requested side on **11 of 11** turned guides with confident fits in both arms, compared with **6 of 11** in the ordinary model. Median whole-face landmark error fell from **4.62 to 2.55 px**.

![Eight fresh paired drawings from the 17,500-update base and the same base with the landmark adapter](figures/diffusion-17500-adapter-fresh.png)

The separate source review mixed 32 real validation drawings with two groups of 32 generated drawings from disjoint noise inputs. Close feature pairs numbered **144** and **149** for the two generated sets, compared with **21** in the real set. The adapter gives explicit control of head turns. Both sets still show uneven outlines, smudged lips and repeated styles.

### Give the landmark features a softer weight

An adapter can sketch the intended pose before the rest of the U-Net draws the portrait. At scale `s`, we add `w Aₛ(poolₛ(H))` to the encoded image features. A weight `w = 0` gives exactly the original denoiser, `w = 1` gives the full adapter, and `w = 0.65` keeps about two thirds of each projected feature. The U-Net uses one forward pass at each denoising call. We compare the full and softer weights using the same 64 starting tensors and training guides on the 17,500-update base. [Mou et al., weighted feature addition, Figure 3](https://arxiv.org/pdf/2302.08453#page=4) · [Live pose explorer](../../notebooks/02_stylegan_baseline_and_extensions.ipynb)

![Eight same-noise pairs with full and softer guides and their measured pixel differences](figures/diffusion-17500-adapter-strength.png)

The median absolute RGB change was **4.11** on the 0–255 scale. The last row shows where the small changes occurred. At the softer weight, median landmark error rose from **2.55 to 2.99 px** and the requested side was reproduced in 10 of 11 confidently detected turned faces, compared with 11 of 11 at full weight. Close feature pairs rose from **149 to 164**. Both iris counts were small, with four and two large gaps on 54 jointly eligible faces. The remaining studies keep the full weight as the pose-control reference.

### Choose four faces with one requested pose

For each of 64 training guides, we draw four portraits from different noise tensors. The two ranking rules within each quartet share exactly the same 28 landmark positions. The second rule adds the eye-pair screen. In this run it replaced nine choices and cut the count of large iris or aperture gaps from **12 to 3** among the same 59 eligible portraits. The seven turned guides kept their selected portrait, and the generated face was on the requested side in all seven. [Eye checks](../research-results/resolution64/study/diffusion-adapter-eye-selection-179060/anatomy.csv) · [Pose checks](../research-results/resolution64/study/diffusion-adapter-eye-selection-179060/pose-screen.csv)

![Eight changed choices where the two portraits in each column use the same landmark guide](figures/diffusion-adapter-eye-selection-179060.png)

The screen helped the measured eye defect on changed quartets. Across both selections the generated source was usually identifiable. Close Inception pairs numbered 247 and 245 for the two selections, compared with 221 from ordinary guided draws and 21 from the real reference.

## Move the pose guide to 20,000 updates

We transfer the same frozen 15,000-update adapter to the 20,000-update denoiser. The experiment uses the same 64 noises as the 20,000-update checkpoint comparison and a new set of guides. Median distance from the requested landmarks falls from **4.36 to 2.30 px**. For the ten confidently matched turned guides, the face turns to the requested side in six ordinary draws and nine guided draws. The iris and aperture screens flag the same number of jointly eligible portraits with both settings. [Guide accuracy](../research-results/resolution64/study/diffusion-20000-adapter-fresh-review/guide-accuracy.csv) · [Eye checks](../research-results/resolution64/study/diffusion-20000-adapter-fresh-review/eye-crossings.csv)

![Eight new 20,000-update portraits with and without the transported landmark adapter](figures/diffusion-20000-adapter.png)

In column 7 the guide brings the eyes back into view, and a broken frame line remains. On the full comparison, squared Inception MMD rises from **0.0124 to 0.0170** against a new validation draw, and close pairs fall from **104 to 86**. Two blind reviews of 24 pairs favour the ordinary setting in 17 decisions and the guide in nine, with 22 ties. The guide offers control over position. We keep the ordinary 20,000-update setting as the reference for unrestricted drawing quality.

## Refit the pose guide on a later base

The left eye can take up fewer pixels than the right eye in a turned head. The relevant question is whether both eyes, the nose and the jaw fit the same turn. AniFaceDrawing uses partial strokes to guide where the facial features go and uses a pretrained generator to complete the drawing. ControlNet freezes a trained denoiser while fitting new layers for spatial conditions. Our four-scale adapter is much smaller and takes 28 landmark heatmaps as its spatial input. [AniFaceDrawing, section 4](https://arxiv.org/html/2306.07476v1#S4) · [ControlNet, section 3](https://arxiv.org/html/2302.05543#S3)

![Published examples of how partial eye and face strokes guide AniFaceDrawing](https://arxiv.org/html/2306.07476v1/fig10.png)

*Huang et al., Figure 10. The successive sketches show how the specified lines accumulate while the system fills in the rest of the portrait. [Original figure and caption](https://arxiv.org/html/2306.07476v1#S6.F10) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0)*

The adapter was originally fitted at 15,000 updates. We carry its 133,632 weights over to the 27,500-update base. Then we fit a second copy for 640 updates with the new base frozen. The two drawings start from the same noise and guide. This separates what the old projections can do on the new base from what they learn after seeing its features during training.

```text
transported = D(27,500-update base, original adapter, noisy image, guide)
refitted    = D(27,500-update base, updated adapter, noisy image, guide)
turn ratio  = (nose x − midpoint of outer cheeks) / cheek width
```

For the turn ratio, we first align the landmark coordinates to the eye-centre line. The ratio is a 2D displacement. Human photo models with camera labels and AnimeCeleb, which renders characters with independently specified head angles and expression coefficients, can evaluate angles more directly. Our guide retains the apertures and shapes from real anime portraits, including deliberately unequal eyes. [AnimeCeleb, section 3](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136680405.pdf) · [Landmark calculation](../../src/face_balance.py)

### The original guide on the new base

On 64 fresh inputs, the transported guide brings the median landmark error from **4.56 to 2.46 px**. Among the 12 guides with a clear turn, it produces the requested side in 11 cases, up from nine without a guide. The dark mark between the eyes in pair 19 persists in both versions.

### The extra training changes only the guide

The unconditioned base still has 335 identical tensors. Given the same noise, the two adapters produce identical images when their guides are withheld. A balanced probe places eight held-out guides in each of three groups: left turn, near-frontal and right turn. We compare both adapters on the same 24 guides and repeat with reflected guides. For the 16 clearly turned original guides, the requested direction is recovered in **11 of 16** without a guide, **14 of 16** with the transported adapter and **15 of 16** with the refit. The reflected guides move from 14 to 13 of 16.

On all 24 original guides, refitting improves the mean paired landmark error by **0.15 px**, with a 95% bootstrap interval of **0.07 to 0.23 px**. In the turned subset the corresponding improvement is **0.17 px** (0.07 to 0.29 px). The points can be closer to their targets while the eye and mouth edges remain almost unchanged. [Paired geometry](../research-results/resolution64/study/diffusion-27500-pose-refit/balanced-probe/paired-geometry.csv) · [Training readings](../research-results/resolution64/study/diffusion-27500-pose-refit/balanced-probe/refit-training.csv)

![Three drawings of the same eight noises, including left and right turns, with the layout cues above](figures/diffusion-27500-pose-refit.png)

*The first three columns use left-turn guides, the next two near-frontal guides and the final three right-turn guides. The rows keep the RGB pixels at native 64 × 64 and enlarge them for inspection.*

### See if the better fit changes the drawings

On 64 fresh noises and guides, the median point error for the 12 turned guides drops from **2.45 to 2.35 px**, with **11 of 12** turns on the requested side in both settings. Inception MMD² moves from 0.0085 to 0.0070. Close feature pairs rise from 140 to 161, compared with 21 among the real validation drawings. The automatic aperture flags stay at six of 55 comparable faces. [Point errors](../research-results/resolution64/study/diffusion-27500-pose-refit/refitted-versus-transported/guide-accuracy.csv) · [Feature metrics](../research-results/resolution64/study/diffusion-27500-pose-refit/refitted-versus-transported/features.csv) · [Close pairs](../research-results/resolution64/study/diffusion-27500-pose-refit/refitted-versus-transported/repetition.csv) · [Eye checks](../research-results/resolution64/study/diffusion-27500-pose-refit/refitted-versus-transported/eye-crossings.csv)

Both noticed the stray line on the nose in pair 19. The extra fit improves position measurements on these guides. The images are visually close across the two guided settings, and the linework defects remain apparent.

### Release the guide before drawing fine details

We also ran the same 64 inputs with the pose guide active only while `σ ≥ 2`. Both settings drew the requested side in 11 of 12 turned cases. Releasing the guide earlier raised their median landmark error from **2.35 to 3.07 px**. Six of 55 jointly eligible portraits had large differences in eye aperture in each arm. The eyes are drawn differently in some of these pairs, and the mouth in column 4 is still hard to read. We keep the full guide for the pose-controlled reference. [Guide accuracy](../research-results/resolution64/study/diffusion-27500-pose-refit/early-release/guide-accuracy.csv) · [Eye checks](../research-results/resolution64/study/diffusion-27500-pose-refit/early-release/eye-crossings.csv)

![The same eight noises and guides sampled throughout, or released when sigma falls below two](figures/diffusion-27500-adapter-refit-early.png)

### Give the portrait a newly sampled layout

An eye can be smaller on the far side of a turned face. A useful prior therefore draws the eyes, nose, mouth and jaw together for that turn. Cootes and Taylor modelled shape distributions with a mixture of local variations. Here we divide the training landmarks into three groups using the image-space turn ratio, with cutoffs at −0.2 and +0.2. Each group has its own mean and covariance. We retain the leading directions until they explain at least 99.5% of the variation. [Cootes and Taylor, shape variation](https://doi.org/10.1016/S0262-8856(98)00175-9) · [Gooya et al., mixtures of local point models](https://eprints.whiterose.ac.uk/id/eprint/135010/)

Let `p` be the 28 landmarks. We use the midpoint `o` between the eyes, the eye separation `s`, and the rotation `R` of the eye line to put the points in a common frame. With eyes 20 pixels apart, a change of 0.1 in this frame moves a point by 2 pixels before rotation.

```text
q_anchor = Rᵀ (p_anchor − o) / s
q_new    = q_anchor + 0.4 × U_pose √Λ_pose × ε
p_new    = o + s × R q_new
```

`U_pose` and `Λ_pose` are the covariance directions and variances for the requested turn. The Gaussian draw `ε` mixes their changes so neighbouring features can move together. The crop position, eye separation and roll come from the anchor. We draw again if a proposal leaves the requested turn group or fails the basic geometry checks. Each group learns from drawings with the eye asymmetries common in that view. [Fitting and sampling](../../src/landmark_prior.py)

We first tested sampling around the group mean, once on crop coordinates and once after eye alignment. In a 512-shape audit, the median near-frontal layout error was **0.0343** for held-out annotations, **0.0481** for crop-coordinate sampling and **0.0484** for eye-aligned mean sampling. The mean-based versions also had higher errors on both turned groups. Drawing small changes around a selected shape brought the near-frontal value to **0.0422**. It also kept the turned groups closer to the real drawings. Among near-frontal local samples, the median distance from the closest training shape was **1.04 px** and the exact-match count was zero. Held-out shapes had a median distance of **1.60 px**. We use the local variant for the portrait comparison. [Crop-coordinate audit](../research-results/resolution64/study/diffusion-30000-pose-prior/raw-fit/shape-summary.csv) · [Aligned audit](../research-results/resolution64/study/diffusion-30000-pose-prior/aligned-fit/shape-summary.csv) · [Local audit](../research-results/resolution64/study/diffusion-30000-pose-prior/local-fit/shape-summary.csv)

The image test uses 64 identical starting noises for three settings. The first uses the ordinary 30,000-update EMA. The other two attach the same refitted four-scale adapter to that EMA and use it throughout sampling. One supplies the selected empirical guides. The other supplies locally sampled shapes with the same crop placement and coarse turn group. This measures what changes when only the guide's finer geometry is varied.

![Empirical and sampled landmark layouts above three rows of native 64 px anime faces](figures/diffusion-30000-pose-prior.png)

The new points moved a median of **0.97 px per landmark** in this draw. Both guided settings turned to the requested side in **12 of 14** cases, with **7 of 14** for ordinary sampling. The turned guides comprised 12 left turns and two right turns. Median distance to their own turned targets was **3.31 px** with the empirical guides and **3.49 px** with the sampled ones. [Matched guide geometry](../research-results/resolution64/study/diffusion-30000-pose-prior/paired-guides.csv) · [Empirical accuracy](../research-results/resolution64/study/diffusion-30000-pose-prior/empirical/guide-accuracy.csv) · [Sampled accuracy](../research-results/resolution64/study/diffusion-30000-pose-prior/local/guide-accuracy.csv)

| Setting | Near-frontal shape error | Near-frontal error, low pass | Inception MMD² | Close feature pairs |
| --- | ---: | ---: | ---: | ---: |
| Real validation | 0.0362 | 0.0481 | | 21 |
| Ordinary EMA | 0.0588 | 0.0598 | 0.0065 | 134 |
| Empirical guide | 0.0526 | 0.0525 | 0.0080 | 205 |
| Sampled guide | 0.0541 | 0.0502 | 0.0083 | 204 |

We included six left turns, two right turns and 16 near-frontal guides in the 24 shuffled triplets. [Blind triplets](figures/diffusion-30000-pose-prior-blind.png) ·  · [Portrait summary](../research-results/resolution64/study/diffusion-30000-pose-prior/portrait-summary.csv)

The generated indices were disjoint from the triplet panel and from each other. The new guides are useful for specifying head turns. The higher close-pair counts and the source test support retaining ordinary sampling as the unrestricted reference.

### Let the guide change the layout first

An eye-corner mark can be a few pixels wide, while the placement of the eyes, nose and jaw spans much of the image. ILVR guides a denoising trajectory with the low-frequency content of a noisy reference. Here the layout comes from plausible points sampled from the anime training split. We filter the change made by our landmark adapter so that it can still affect large regions without directly adding thin lines. [Choi et al., ILVR, §3](https://openaccess.thecvf.com/content/ICCV2021/html/Choi_ILVR_Conditioning_Method_for_Denoising_Diffusion_Probabilistic_Models_ICCV_2021_paper.html) · [Authors’ visual examples](https://github.com/jychoi118/ilvr_adm#results)

![Examples of image generation with low-frequency conditioning from the ILVR authors](https://user-images.githubusercontent.com/36615789/133278340-48050da2-192b-4851-87ab-ba090545886a.png)

*Author figure from the ILVR project. The examples use image references. Our experiment instead asks how much of a landmark guide's effect should enter a prediction. [Original figure](https://github.com/jychoi118/ilvr_adm#abstract)*

At each step with `σ ≥ 2`, we ask the same denoiser for a clean RGB estimate twice. `Dpose` sees the landmarks and `Dbase` sees only the noisy image. We keep the whole base prediction and smooth the difference. Below `σ = 2`, both pilot arms use `Dbase` to finish the drawing.

```text
change      = Dpose(x, σ) − Dbase(x, σ)
pooled draw = Dbase(x, σ) + up64(avgpool8(change))
```

`avgpool8` averages each 8 × 8 block, leaving an 8 × 8 grid that `up64` bilinearly expands to 64 × 64. A constant colour shift survives this operation. A residual alternating between +1 and −1 from column to column averages to zero. Dark outlines can still come from the full base prediction. The images begin with the same noise and use the same sampled head layouts in both arms. Distance to the requested points measures how faithfully the guide was followed. We also check the whole-face geometry relative to held-out drawings and compare face plausibility with the arms hidden. [Sampling implementation](../../src/diffusion_guidance.py) · [Comparison script](../../scripts/compare_anime_diffusion_checkpoints.py)

For both arms, use the four-scale refit on the 30,000-update EMA and the local pose prior described above. Draw 64 portraits with `--seed 314041 --training-guides-seed 314042 --steps 18 --landmark-min-sigma 2`. Add `--landmark-pool 8` for the pooled arm. Compare the full and pooled archives in that order with `--compare-landmark-pool --lowpass-layout --features --seed 350233`.

![Eight matched anime portraits drawn with the full or pooled guide, below held-out faces](figures/diffusion-30000-pose-early-lowpass.png)

Each arm drew 64 images. The pooled version changed the output by a median **7.03 RGB levels** per pixel and **3.38 levels** after averaging 8 × 8 blocks. It reached the intended side in **9 of 14** clearly turned layouts, compared with **12 of 14** for the full guide. Median landmark distance to the guide across all 64 pairs rose from **3.66 to 4.50 px**. [Matched settings](../research-results/resolution64/study/diffusion-30000-pose-early-lowpass/comparison-settings.json) · [Guide accuracy](../research-results/resolution64/study/diffusion-30000-pose-early-lowpass/guide-accuracy.csv)

| Setting | Median near-frontal shape error | Inception MMD² | Inception coverage |
| --- | ---: | ---: | ---: |
| Held-out drawings | 0.0372 | | |
| Full early guide | 0.0500 | 0.0068 | 0.9062 |
| Pooled early guide | 0.0543 | 0.0063 | 0.9375 |

The shape error measures distance from geometry measured in training faces at a similar estimated turn. It is normalised by eye separation. Both the main detector and the separate probe found higher near-frontal shape error with pooling. Feature coverage improved, and MMD² fell slightly on this sample. The two measures describe different properties. [Main detector](../research-results/resolution64/study/diffusion-30000-pose-early-lowpass/anatomy.csv) · [Separate probe](../research-results/resolution64/study/diffusion-30000-pose-early-lowpass/probe-anatomy.csv) · [Feature results](../research-results/resolution64/study/diffusion-30000-pose-early-lowpass/features.csv)

In pair 4 both arms retain the same dark mark near the mouth. The full guide remains the pose-control reference because it follows the intended turn more reliably.

## Keep the surrounding pixels during an eye redraw

The cheek, fringe and bridge of a pair of glasses tell us where an eye belongs. We use the 20,000-update EMA to redraw the eye strip while holding pixels outside it fixed. RePaint illustrates how to condition an existing diffusion model on visible pixels during sampling. We use the same principle with the deterministic EDM solver and a single Gaussian noise tensor across noise levels. [Lugmayr et al., Figure 2 and §4.1](https://openaccess.thecvf.com/content/CVPR2022/papers/Lugmayr_RePaint_Inpainting_Using_Denoising_Diffusion_Probabilistic_Models_CVPR_2022_paper.pdf#page=3) · [Karras et al., Algorithm 1](https://arxiv.org/abs/2206.00364)

Let `y` be the source portrait, `m` be 1 inside the editable strip and `ε` be the saved noise. At each denoiser call we use the current sample inside the strip. Outside it the network sees the source pixels at the current noise level. The predicted clean value outside the strip is then set to the source.

```text
input to denoiser = m × xσ + (1 − m) × (y + σ ε)
next clean estimate = m × D(input, σ) + (1 − m) × y
```

For example, at `σ = 0.9`, a known pixel with value −0.2 and noise 0.5 enters the denoiser as 0.25. The clean estimate returns −0.2 at that pixel. Both editing arms start at `y + 0.9 ε` and use the same 18 Heun steps. The final-composite arm denoises the whole portrait, then replaces the same outside pixels once at the end. The context arm repeats the two expressions above at every denoiser call. The editable rectangle spans the detected eye contours with five pixels of padding. [Experiment script](../../scripts/evaluate_anime_masked_edm.py) · [SDEdit starting principle](https://arxiv.org/abs/2108.01073)

For a controlled comparison, we simulate one smeared eye on each sampled validation drawing, using a seven-pixel blur shifted four pixels. The original drawing supplies a target. These two checks ask whether the model can recover an observed eye and whether it creates a more convincing drawing.

![The same original anime portraits, their editable eye strips and the contextual redraw at two strengths](figures/diffusion-20000-masked-edm.png)

All pixels outside the editable strip stayed fixed in both arms and at both strengths. For 24 damaged validation drawings, the contextual redraw reduced the mean damaged-region error from 59.96 to **58.82** at `σ = 0.9` and to **58.53** at `σ = 1.6`, on a 0–255 scale. Both paired 95% intervals against the damaged input included zero. In the rest of the editable strip, contextual redrawing added **16.08** and **21.42** levels of error respectively. It changed those undamaged pixels less than the final composite did. Both methods had essentially the same error in the damaged region. [Paired differences](../research-results/resolution64/study/diffusion-20000-masked-edm/validation-paired-effects.csv)

The stronger redraw can deepen an iris or introduce a partial frame. This batch gives little support for making it a default stage.

### Learn the missing region during training

We trained a separate adaptor with 50,688 trainable weights on the frozen 20,000-update denoiser. It receives the visible RGB pixels plus a binary channel that marks the missing area. Each training batch hides the left eye, right eye or both eyes. For an editable mask `m`, the per-image loss is `λ(σ) × sum(m × RGB squared error) / (3 × sum(m))`. Dividing by the number of marked pixels gives the same overall weight to a small eye and a larger strip. Checks verified that the backbone stayed identical. [Palette inpainting method and examples](https://research.google/pubs/palette-image-to-image-diffusion-models/) · [Training script](../../scripts/train_anime_masked_adapter.py) · [Training log](../research-results/resolution64/study/diffusion-20000-masked-edm/adapter-training.csv)

With `σ = 0.9`, validation error in the damaged region was **58.82** for contextual projection with the frozen baseline, **58.85** with the 400-update adaptor and **58.90** with the 800-update adaptor. The controls were identical across runs. On the same generated inputs, the learned cue changed the editable RGB pixels by a median of **0.90** or **0.92** levels compared with projection alone. This small adaptation produced little restoration benefit. [400-update results](../research-results/resolution64/study/diffusion-20000-masked-edm/adapter-400/validation-summary.csv) · [800-update results](../research-results/resolution64/study/diffusion-20000-masked-edm/adapter-800/validation-summary.csv)

![Eight source portraits and eye-strip fills when the marked pixels start as noise alone](figures/diffusion-20000-masked-adapter-fill.png)

We also started the editable pixels from noise alone at `σ = 3`, with the same inputs and the 800-update adaptor. Its damaged-eye error rose to **78.83**, compared with **59.96** for the damaged input. It added **70.07** levels of error to the previously intact part of the strip. The straight boundaries in the figure come from the edited rectangle. The fixed surrounding pixels stayed exact. [Noise-only fill results](../research-results/resolution64/study/diffusion-20000-masked-edm/adapter-800-fill/validation-summary.csv)

### Return to a noisier eye before drawing it again

RePaint revisits some noise levels so the unknown part has more chances to agree with the visible context. The original work uses a discrete DDPM. We test the same idea with the continuous EDM noise scale and the 30,000-update anime denoiser. An editable box covers one eye, and the other eye supplies context about gaze and drawing style. [Lugmayr et al., section 4.2 and Figure 7](https://openaccess.thecvf.com/content/CVPR2022/papers/Lugmayr_RePaint_Inpainting_Using_Denoising_Diffusion_Probabilistic_Models_CVPR_2022_paper.pdf#page=5)

![The RePaint authors show how additional resampling helps join an inpainted region to the surrounding image](https://user-images.githubusercontent.com/11280511/150822917-737c00b0-b6bb-439d-a5bf-e73238d30990.png)

*Example from the authors' RePaint repository. The number of resamples varies across columns, and the masked region stays fixed. [Original example](https://github.com/andreas128/RePaint#how-to-harmonize-the-generated-with-the-known-part)*

Let `σ_low` be the noise scale after a Heun step and `σ_high` its starting scale. Independent Gaussian variances add. The following extra noise brings the editable area back to the higher scale, and we repeat the reverse step with the same context rule.

```text
restored higher-noise state = lower-noise state + √(σ_high² − σ_low²) × ε
ε ~ standard normal, drawn independently for each jump
```

For example, returning from `σ_low = 0.8` to `σ_high = 1` adds noise with standard deviation **0.6**. The two variances add to `0.8² + 0.6² = 1`. The fixed context uses the original pixels and a saved noise tensor whenever the network reads a state. The final composition copies the original pixels outside the eye box.

Both arms start at `σ = 1.6` on the same partially noised portrait. The control uses 24 Heun steps. The jump arm uses 18 Heun steps and repeats six interior intervals, adding two model calls per repeat. A final Euler step gives **47 denoiser calls in each arm**. On 48 held-out drawings, a seven-pixel blur shifted four pixels creates a known defect in one eye. We score the damaged block and its previously clean border. Separately, we select eight suspected eye defects from a fresh 128-portrait draw. We use the landmarks to find candidate eyes, then review each crop before marking a side. Closed and obscured eyes can be plausible parts of the drawing. [Sampler](../../src/diffusion.py) · [Eye-redraw experiment](../../scripts/study_anime_eye_redraw.py)

![Clean and damaged validation drawings and the two reconstructions at equal compute](figures/diffusion-30000-local-eye-redraw-validation.png)

| Setting | Mean RGB error in damaged eye | Mean RGB error in clean border |
| --- | ---: | ---: |
| Damaged input | 59.86 | 0.00 |
| 24-step redraw | 59.61 | 19.45 |
| Redraw with jumps | 58.17 | 21.21 |

Jumping recovered slightly more of the damaged eye and altered more of its previously clean border. Against the 24-step redraw, the mean reduction was **1.43 RGB levels** on the 0–255 scale, with a paired 95% bootstrap interval of **0.21 to 2.64**. The jump arm improved the damaged region in **29 of 48** examples. The original pixels outside the larger eye box stayed exact in both arms. [Validation measurements](../research-results/resolution64/study/diffusion-30000-local-eye-redraw/validation-summary.csv) · [Paired difference](../research-results/resolution64/study/diffusion-30000-local-eye-redraw/validation-paired.csv)

![Eight marked generated eyes with the editable box and both redraws](figures/diffusion-30000-local-eye-redraw-generated.png)

Both kept the original glasses in pair 4. The generated results support case-by-case review of marked repairs.

## Repair a marked line between the eyes

The dark mark in the 27,500-update review sits between two readable eyes. Replacing an entire eye strip would also redraw the eyelids and their highlights. This experiment fills thin, explicitly marked strips. The training masks lie between the two inner eye corners and vary in width, height and tilt. Wan et al. describe the gap between artificial damage and scratches in real photographs. Here the known-target benchmark uses artificial strokes and the generated example is evaluated separately. [Photo restoration paper and examples](https://arxiv.org/html/2004.09484#S1)

For each marked pixel, look up the nearest unmarked rows above and below it in the same column. Interpolate their RGB values by distance. A small convolutional network can then correct that estimate using the neighbouring pixels. The last convolution starts at zero, so its first output matches interpolation exactly. A third setting runs the frozen EDM from the interpolated portrait at `σ = 0.9` and projects the known pixels back at every step.

```text
v = (row − row above) / (row below − row above)
interpolated RGB = (1 − v) × RGB above + v × RGB below
corrected RGB = interpolated RGB + 0.25 × tanh(local CNN output)
```

The last expression applies within the marked strip, in the model's [−1, 1] RGB scale. Every unmarked pixel comes from the input. The benchmark scores absolute RGB error within the marked pixels against the undamaged drawing. [Repair implementation](../../src/portrait_line_repair.py) · [Benchmark](../../scripts/study_anime_line_repair.py)

![Held-out anime faces before adding a removable line, after the added line, and after three repairs](figures/diffusion-27500-line-repair-validation.png)

In the first draw, 64 held-out portraits had a median of 13 marked pixels each. Mean error was **154.17** RGB levels after adding the dark mark, **10.14** with interpolation, **9.15** with the 11,955-parameter network and **10.14** with EDM. Against interpolation, the network reduced mean error by **0.99** levels with a paired 95% bootstrap interval of **0.13 to 1.84**. It improved 32 of 64 portraits. The median error was 6.95 for interpolation and 7.04 for the network. Both statistics matter because a few large errors can move the mean. [First draw](../research-results/resolution64/study/diffusion-27500-line-repair/first-draw/validation-summary.csv) · [Paired differences](../research-results/resolution64/study/diffusion-27500-line-repair/first-draw/paired-validation.csv)

In a second run with new training and validation draws, interpolation, the network and EDM had mean errors of **13.54**, **11.78** and **12.72** respectively. The network improved 46 of 64 portraits, with a paired mean improvement of **1.75** levels (0.91 to 2.63). Three source illustrations occurred in both validation draws, with a new mask and added mark on each. The network helped on this simulated repair task. The generated example below only needs the interpolation. [Second draw](../research-results/resolution64/study/diffusion-27500-line-repair/second-draw/validation-summary.csv) · [Paired differences](../research-results/resolution64/study/diffusion-27500-line-repair/second-draw/paired-validation.csv)

![A generated portrait with its six-pixel line before and after interpolation](figures/diffusion-27500-line-repair-case.png)

On the generated example, all six marked pixels changed and the other 4,090 stayed exact. The mark was selected after the earlier portrait review. Dark strips in the same region can be part of the drawing. For example, the two portraits below have a strand of hair and eyeglass frames. These cases illustrate why the study uses a reviewed mask.

![Generated portraits where dark marks close to the nose are plausible hair or eyeglass frames](figures/diffusion-27500-line-repair-keep.png)

## Teach geometry while denoising

During training, the clean portrait is available before adding noise. We already know which head turn, expression and lid shape belong to that illustration. A small frozen landmark probe reads the clean crop and the denoiser's reconstruction. We add a penalty when the two estimates differ. An existing face restoration study uses a face-specific feature loss for a related purpose. Our probe estimates 28 anime points, so the extra signal describes geometry. [OSDFace, facial identity loss](https://arxiv.org/abs/2411.17163) · [Probe implementation](../../src/landmarks.py)

```text
clean points     = probe(clean training crop)
predicted points = probe(denoise(noisy crop, σ))
training loss    = EDM loss + 2 × smooth L1(predicted points, clean points)
```

Use the extra term on geometrically valid crops at `0.25 ≤ σ ≤ 1`. The probe reads the clean crop after the same flip as the noisy input. A real wink or turn therefore supplies its own target shape. The labels used to screen the training data and the external evaluation probe share a landmark convention.

On two real training crops at σ = 0.5, the term changed the total loss from 0.14182 to 0.14234 and changed the denoiser gradient. The probe parameters received no gradients. With both geometry gates off, the loss was identical to the ordinary objective and the largest gradient difference was below `2 × 10⁻⁹` in the CPU check. This checks that the extra path runs and is gated.

For the matched pilot, continue the 22,500-update EMA for 480 updates with eight crops per batch, seed `231021`, and the reviewed crop ledger. Use `--device cpu --precision fp32 --lr 8e-5 --warmup 1`. Repeat with `--geometry-weight 2 --geometry-probe outputs/resolution64/study/landmark-probe-seed29-8epochs/probe.pt`. Draw 64 samples per arm with seed `231022` and compare with `--compare-geometry-loss --features --source-both --source-disjoint` and the five validation exclusions. [Trainer](../../scripts/train_anime_diffusion.py) · [Paired review](../../scripts/compare_anime_diffusion_checkpoints.py)

The two runs finished with matching configurations apart from the extra loss and with identical data and dropout random streams. The median per-image RGB change was **0.443** levels. Among 57 jointly eligible faces, both arms flagged two large iris gaps and five large opening gaps. The near-frontal landmark residual increased from **0.0544 to 0.0591**. Squared MMD was 0.01030 and 0.01031, and close pairs rose from 94 to 98. Glasses and eye contours still broke in both arms.

![The same eight outputs with uniform EDM training and landmark feature matching](figures/diffusion-22500-landmark-loss.png)

### Guide the estimated face shape

The denoiser gives a clean image estimate at each sampling step. A frozen landmark probe can measure that estimate before the sampler takes its next step. Universal Guidance uses losses on clean image estimates to steer a diffusion model. Here we use a single bounded change to the EDM prediction and keep the denoiser weights fixed. [Bansal et al., §3.2](https://arxiv.org/html/2302.07121#S3.SS2)

Let `d` be the average difference between the predicted facial geometry and the median shape residuals of real training faces at a similar turn. The acceptable distance `τ` comes from the upper quartile of the same pose group. When `d` exceeds `τ`, take a small step down the gradient of `d` with respect to the predicted pixels. The weight tapers off for strong turns and skips landmarks that fail the basic geometry checks. Eyelid aperture and iris colour are outside the shape residual. [Pose calibration and residuals](../../src/face_balance.py)

```text
g = gradient of d with respect to the predicted image
g = g − spatial mean of g, separately for each colour channel
a = clip((d − τ) / max(τ, 0.02), 0, 1) × pose weight
guided prediction = original prediction − 0.08 × a × g / max(peak magnitude of g, ε)
```

For example, `d = 0.075` and `τ = 0.05` give half the maximum step on a valid frontal estimate. This limits each colour change to about 5.1 RGB levels in that prediction. The pilot applies the correction only at `0.8 ≤ σ ≤ 5`, when structure is present and the solver still has time to revise it. Kynkäänniemi et al. show why the noise interval is worth testing separately from the strength of guidance. Their figure plots the effect of guidance weight under two interval choices. [Published comparison, Figure 3](https://arxiv.org/html/2404.07724#S4.F3)

For the pilot, use `scripts.guide_anime_diffusion_balance` with the 35,000-update EMA and its ordinary seeded NPZ. Pass `--probe "$probe" --count 32 --step-size 0.08 --interval 0.8 5` and the [reviewed crop ledger](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/training-exclusions.csv). The comparison takes the first 32 inputs from the archive. A separate landmark detector checks whether measured geometry changes, and the matched panel lets us look at the eyes, nose and outline directly. [Pilot script](../../scripts/guide_anime_diffusion_balance.py)

The annotation thresholds activated **5 of 192** per-image denoising evaluations inside the noise interval. The median RGB change was **zero** and two of the 32 output images changed at all. The separate face detector produced identical shape scores for all 32 pairs. A landmark model can estimate closer-to-average shapes than the source annotations, so we also fit the thresholds using that same probe on 1,024 seeded real training crops. Keep all sampling settings fixed and add `--calibrate-probe`. Use `--detector "$detector_directory"` for the independent measurement in either run. [Activation counts](../research-results/resolution64/study/diffusion-35000-pose-balance/annotation-calibration/guidance-activity.csv) · [Independent shape check](../research-results/resolution64/study/diffusion-35000-pose-balance/annotation-calibration/independent-summary.csv)

Calibration on model-predicted landmarks raised activation to **32 of 192** per-image evaluations and changed **eight of 32** finished portraits. The largest mean change for any one portrait was **0.12 RGB levels out of 255**. The independent detector's mean shape change was about **+0.000012**, with a paired interval spanning zero. The two rows keep the same face outlines and eye placement. These settings make a measurable adjustment to the pixels and little perceptible difference to the final faces. [Calibration comparison](../research-results/resolution64/study/diffusion-35000-pose-balance/paired-activity-summary.csv) · [Fitted thresholds](../research-results/resolution64/study/diffusion-35000-pose-balance/probe-calibration/calibration.json) · [Independent measurements](../research-results/resolution64/study/diffusion-35000-pose-balance/probe-calibration/independent-summary.csv)

![Eight matched sample portraits with ordinary denoising or the pose-aware correction](figures/diffusion-35000-pose-balance.png)

## Let a discriminator see the whole portrait

The denoising target supplies a clean illustration for every noisy training crop. Pixel reconstruction rewards getting that particular drawing right. We add a second signal that asks whether the predicted illustration resembles a real crop. In Adversarial Diffusion Distillation, Sauer et al. combine this kind of signal with a frozen diffusion teacher to reduce sampling steps. This pilot uses the ordinary EDM target and the existing 18-step solver. [Sauer et al., §3](https://arxiv.org/html/2311.17042v1#S3)

![Sauer et al. show the flow of noisy inputs, clean predictions and the discriminator](figures/sauer-adversarial-distillation.png)

*Figure 2 cropped from Sauer, Lorenz, Blattmann and Rombach, p. 2. Follow the rendered prediction to the critic. The paper's lower branch supplies a teacher target. Our reconstruction target comes directly from the clean training crop. [Original diagram](https://arxiv.org/html/2311.17042v1#S2.F2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0)*

We reuse the project GAN's global discriminator. Its final score sees the spatial feature grid from the whole face. The same clean crop and its denoised estimate receive the same weight in the discriminator update. The batch weights are a softmax over `−0.5 × (log(σ / 0.5) / 0.55)²`, which favours noise levels near 0.5. The critic's parameters are fixed during the generator gradient, and the generated image is detached during the critic update. [Discriminator code](../../src/stylegan.py) · [Training losses](../../src/diffusion_adversary.py)

```text
x̂           = denoise(x + σ ε, σ)
critic loss = weighted mean of softplus(−C(x)) + softplus(C(x̂))
EDM update  = reconstruction loss + 0.25 × weighted mean of softplus(−C(x̂))
```

A predicted portrait with logit −1 contributes `softplus(1) ≈ 1.31` to the generator's adversarial term. At logit +1 the contribution is `softplus(−1) ≈ 0.31`. Raising the logit reduces this loss. The critic can reward a brightness or contrast cue, so we assess actual face drawings independently of its score. Both continuations start from the 25,000-update EMA and receive 512 batches of 12 with matched inputs and noise.

We also probe the trained critic on held-out denoising predictions at `σ = 0.5`. One edit softens luminance edges while preserving each pixel's chroma. The other reduces chroma while preserving luminance. Both have the same per-image RGB distortion. We compare their score drops and bootstrap the difference across paired crops. This test identifies a preference between the two specific edits. [Probe code](../../scripts/probe_denoising_adversary.py)

### Sharper reconstruction and rougher linework

The two 512-update runs ended with identical random stream states. At `σ = 0.5` on 96 held-out crops, the mean strong-edge contrast deficit shrank from **15.17 to 7.89** luminance levels. The paired improvement was **7.27** levels, with a 95% bootstrap interval of **7.05 to 7.49**. Error in smooth regions rose from **3.27 to 4.24**. The difference is visible as extra marks in some hair and cheek regions when drawing from fresh noise. [Training losses](../research-results/resolution64/study/diffusion-25000-adversarial-review/adversary-training.csv) · [Reconstruction measurements](../research-results/resolution64/study/diffusion-25000-adversarial-reconstruction/denoising-summary.csv) · [Paired intervals](../research-results/resolution64/study/diffusion-25000-adversarial-reconstruction/paired-effects.csv)

![Strong-edge contrast moves closer to zero while smooth-region error rises](figures/diffusion-25000-adversarial-reconstruction.png)

The critic's logit fell by **0.124** after softening luminance edges and by **0.010** after reducing chroma on 64 predictions. Both edits had mean RGB RMS change **5.64** on the 0–255 scale. The paired drop difference was **0.114**, with a 95% interval of **0.103 to 0.125**. This critic responds strongly to the tested edge edits. Shifted contrast can therefore earn a favourable score even when the face gains visible marks. [Matched edits](figures/diffusion-25000-adversary-probe.png) · [Logit measurements](../research-results/resolution64/study/diffusion-25000-adversary-probe/critic-perturbation-summary.csv)

![Real examples and matched generations after the uniform and critic-trained continuations](figures/diffusion-25000-adversarial.png)

The trained critic accepted **64 of 64 critic-trained draws** at the zero-logit threshold. It also accepted **41 of 64 uniform draws** and **45 of 64 held-out drawings**. A random held-out drawing ranked above a random critic-trained draw in just **8.6%** of comparisons. This is a concrete case where the training critic and the visual review disagreed.

The median difference between the continuations was **7.46 RGB levels** on the same 64 noises. Squared Inception MMD fell from **0.0147 to 0.0129** and coverage rose from **0.797 to 0.844**. Close feature pairs increased from **84 to 127**, with 21 in the held-out set. Among 55 jointly eligible faces, large aperture differences fell from four to two and iris gaps rose from four to five. The 0.25-weight experiment strengthened lines and increased texture errors. We retain the ordinary model for the next checkpoint comparison. [Feature scores](../research-results/resolution64/study/diffusion-25000-adversarial-review/features.csv) · [Close pairs](../research-results/resolution64/study/diffusion-25000-adversarial-review/repetition.csv) · [Eye checks](../research-results/resolution64/study/diffusion-25000-adversarial-review/eye-crossings.csv)

### Measure the finest lines

Radial spectra summarise how quickly luminance changes across an image. A pattern at 0.25 cycles per pixel repeats every four pixels. We subtract each portrait's mean luminance and taper the borders with a Hann window. Then we group Fourier power by its distance from the centre and measure the fraction in radial bins centred from 0.25 to 0.50 cycles per pixel. These frequencies capture fine lines and small texture changes. Corvi et al. study radial and angular spectra across several generator families. Here the same measure describes the visual effect of changing one training loss. [Corvi et al., CVPR Workshops 2023](https://openaccess.thecvf.com/content/CVPR2023W/WMF/html/Corvi_Intriguing_Properties_of_Synthetic_Images_From_Generative_Adversarial_Networks_to_CVPRW_2023_paper.html)

```text
P(k) = sum of |FFT[window × (luminance − mean luminance)]|² in radial bin k
fine-detail share = 100 × sum(P(k), k = 16…32) / sum(P(k), k = 1…32)
```

The uniform draws averaged **9.81%** in that band and held-out drawings averaged **10.93%**. At adversarial weight 0.25, the same 64 starting noises gave **13.74%**. The average paired change was **3.93 percentage points**, with a bootstrap interval of **3.51 to 4.39**. This measures the amount of fine variation. An extra streak in the hair and a neatly drawn eyelash both contribute. [Spectrum plot](figures/diffusion-25000-adversarial-spectra.png) · [Band measurements](../research-results/resolution64/study/diffusion-25000-adversarial-spectra/detail-band-summary.csv) · [Paired interval](../research-results/resolution64/study/diffusion-25000-adversarial-spectra/paired-detail-difference.csv)

### Turn down the critic

We repeated the 512-update continuation with weight 0.05 and the same starting EMA, training batches and random states. All three settings received the same 64 fresh sampling noises at 18 Heun steps. For the held-out reconstruction check, we corrupted the same 96 clean crops at σ = 0.5. A smaller edge-contrast deficit means recovered edges were closer in strength to the clean target. A smaller smooth-region error means fewer changes in areas such as a cheek or a flat part of the background.

| Setting | Fine-band share from fresh draws | Edge-contrast deficit | Smooth-region error |
| --- | ---: | ---: | ---: |
| Uniform continuation | 9.62% | 15.17 | 3.27 |
| Critic weight 0.05 | 12.39% | 9.94 | 3.85 |
| Critic weight 0.25 | 13.14% | 7.89 | 4.24 |
| Held-out validation crops | 10.12% | | |

![Luminance spectra for uniform and lower-weight critic samples and the same validation draw](figures/diffusion-25000-adversarial-light-spectrum.png)

The smaller weight brought the fine-band share partway back, while keeping it above the validation crops. It also kept more of the smooth region intact during reconstruction than 0.25. On the 64 fresh draws, the smaller-weight discriminator gave positive scores to **64 of 64** of its own generated portraits and **45 of 64** held-out drawings. The score dropped about ten times as much after reducing edge contrast as after reducing chroma by the same RGB RMS amount. [Low-weight spectrum](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/adversarial-light-spectra/detail-band-summary.csv) · [High-weight spectrum](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/adversarial-dose-spectra/detail-band-summary.csv) · [Reconstruction](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/adversarial-light-reconstruction/denoising-summary.csv) · [Critic scores](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/adversary-light-probe/critic-source-scores.csv) · [Perturbation test](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/adversary-light-probe/critic-perturbation-summary.csv)

![Twenty-four shuffled comparisons of two 64 px anime portraits generated from the same noise](figures/diffusion-25000-adversarial-light-blind.png)

The eye-colour flag count stayed at **2 of 57** jointly eligible images. The same near-neighbour threshold counted **64** close generated pairs for uniform training, **113** for the low-weight critic and **21** among the 64 validation crops. In examples 5 and 19, uneven lines cross the eyes in both versions. We keep uniform sampling as the reference for facial quality.

## Denoise from either direction

A portrait can turn left or right, or keep one eye hidden behind hair. If the sketch is reflected, the turn and the occlusion should follow it. This is a property of the mapping from a noisy input to a clean image. We tested it by running the same frozen denoiser on the original and the horizontal reflection, then putting both predictions back into the original orientation before averaging. Group averaging has also been studied in diffusion image restoration. This test uses unconditional generation and averages at every Heun evaluation. [Equivariant sampling, Wu et al.](https://openaccess.thecvf.com/content/WACV2026/html/Wu_Equivariant_Sampling_for_Improving_Diffusion_Model-based_Image_Restoration_WACV_2026_paper.html)

```text
D(x, σ) = predicted clean image from noisy state x
F        = horizontal reflection, with F(F(x)) = x
A(x, σ) = (D(x, σ) + F(D(F(x), σ))) / 2
A(F(x), σ) = (D(F(x), σ) + F(D(x, σ))) / 2 = F(A(x, σ))
```

In a six-step CPU check using the real 25,000-update checkpoint, the generated result from reflected noise matched the reflection of the original result exactly. A single portrait still differed from its own reflection by a mean of 0.388 in the solver's RGB units. Eighteen Heun steps require 35 model calls for an ordinary draw and 70 for the flip average.

![Eight matched anime portraits from ordinary Heun sampling and flip-averaged sampling](figures/diffusion-25000-flip.png)

Across 64 fresh noises, four of the 47 jointly eligible drawings moved below the eye-aperture flag and none moved above it. The exact paired sign test was 0.125. The iris-colour count stayed at one. The near-frontal whole-face median remained about 0.048, compared with 0.036 on the reference drawings. For other angles the median rose from 0.050 to 0.070, with only about a dozen images per setting. Inception recall fell from 0.578 to 0.453. These readings give a reason to repeat the aperture comparison on a larger draw. They give little support for a broad improvement in face structure. [Paired eye tests](../research-results/resolution64/study/diffusion-25000-flip-review/eye-crossings.csv) · [Pose groups](../research-results/resolution64/study/diffusion-25000-flip-review/anatomy.csv) · [Feature metrics](../research-results/resolution64/study/diffusion-25000-flip-review/features.csv) · [Shuffled pairs](figures/diffusion-25000-flip-blind.png)

The pink irises in pair 22 remain misshapen in both versions. The review gives some support to individual corrections and leaves their frequency uncertain.

### Repeat with 128 new noises

On the larger draw, the eligible eye-aperture count moved from **12 to 11** out of 106. Four drawings cleared the threshold and three crossed it in the other direction. The exact paired test was 1.0. Iris-colour flags moved from seven to five. Near-frontal layout error edged up from 0.054 to 0.055. Inception recall again fell, from 0.461 to 0.398. Strong aperture differences are still visible, including in the second column. Ordinary Heun remains the default at the same noise count. [Eye checks](../research-results/resolution64/study/diffusion-25000-flip-replication/eye-crossings.csv) · [Layout error](../research-results/resolution64/study/diffusion-25000-flip-replication/anatomy.csv) · [Feature metrics](../research-results/resolution64/study/diffusion-25000-flip-replication/features.csv)

![Matched first eight samples from the larger flip replication with held-out drawings above](figures/diffusion-25000-flip-replication.png)

## Check the ordinary model at 27,500 updates

We continued the compact denoiser and drew 64 portraits from each checkpoint using the same noises. The references are the same 64 validation crops. A smaller landmark error means the detected whole-face layout is closer to the reference shapes for that pose group.

| Setting | Near-frontal shape error | Other-angle shape error | Inception MMD² | Close feature pairs |
| --- | ---: | ---: | ---: | ---: |
| Real validation | 0.035 | 0.039 | | 21 |
| 22,500 updates | 0.054 | 0.060 | 0.0080 | 102 |
| 25,000 updates | 0.055 | 0.067 | 0.0076 | 86 |
| 27,500 updates | 0.051 | 0.065 | 0.0092 | 99 |

![Screened validation faces above matched portraits at 25,000 and 27,500 updates](figures/diffusion-27500-vs-25000.png)

In the comparison with 25,000 updates, flags for unequal eye aperture fell from seven to four among 53 jointly eligible portraits. The iris-colour count was two in both cases. The head angle and overall expression are already similar on these inputs. Hair across the eyes still leaves an extra line in pair 17, and the dark mark at the bridge of the nose remains in pair 19. We keep the earlier checkpoint as the visual reference for this draw. Training continues on the same run.

## Check the ordinary model at 30,000 updates

The next checkpoint drew 64 portraits with the same Gaussian inputs, the same 18-step solver and the same 64 screened validation drawings. Its median change from 27,500 was **4.25** RGB levels per pixel across the matched portraits.

| Setting | Inception MMD² | Coverage | Close feature pairs | Near-frontal shape error | Other-angle shape error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real validation | | | 21 | 0.0350 | 0.0394 |
| 25,000 updates | 0.0076 | 0.953 | 86 | 0.0552 | 0.0670 |
| 27,500 updates | 0.0092 | 0.938 | 99 | 0.0512 | 0.0645 |
| 30,000 updates | 0.0085 | 0.984 | 90 | 0.0511 | 0.0675 |

![Held-out drawings and eight matched native portraits at 27,500 and 30,000 updates](figures/diffusion-30000-vs-27500.png)

The dark line across the nose in pair 19 is visible in both. Across the 64 draws, the iris-colour flags fell from two to zero. Among the 53 jointly eligible pairs, one cleared the iris threshold and none crossed upward, which is too few to establish a recurring effect. Aperture flags stayed at five in the full eligible counts. The later checkpoint is a candidate for the next evaluation. Repeated faces in feature space and the whole-face errors at other angles remain above the validation readings.

## Check the ordinary model at 32,500 updates

The 30,000 and 32,500 EMA checkpoints drew 64 faces from the same Gaussian inputs, seed `318601`, and the same 18 Heun steps. The median absolute RGB change was **4.13** levels on a 0–255 scale. Both draws use the same 64 screened validation references, selected with seed `325041`. [Pixel changes](../research-results/resolution64/study/diffusion-32500-review/paired-rgb.csv) · [Reference ledger](../research-results/resolution64/study/diffusion-32500-review/reference-indices.csv)

![Real reference faces above eight matched generations from the two checkpoints](figures/diffusion-32500-vs-30000.png)

| Setting | Inception MMD² ↓ | Coverage ↑ | Close feature pairs | Near-frontal shape error ↓ | Second probe shape error ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real validation | | | 21 | 0.0317 | 0.0231 |
| 30,000 updates | 0.0086 | 0.859 | 30 | 0.0551 | 0.0280 |
| 32,500 updates | 0.0098 | 0.859 | 35 | 0.0545 | 0.0297 |

Look at the eyes in pair 24 and the mouth in pair 10. Their outlines are still hard to read on both sides. Of 50 jointly eligible eye pairs, one cleared the iris-colour threshold and two crossed above it. The aperture flags changed in both directions and remained at two. The independent landmark models disagree on the direction of the small change in near-frontal shape error. These results give little evidence of a visible improvement at this checkpoint.

## Compare 35,000 updates on fresh noise

We drew 64 portraits each from the 30,000- and 35,000-update EMAs with seed `350131` and 18 Heun steps on CPU. Each pair started from the same noise. The median RGB change was **5.36 levels** on a scale of 0 to 255 and **3.32 levels** after averaging 8 × 8 blocks. [Pixel changes](../research-results/resolution64/study/diffusion-35000-review/paired-rgb-change.csv) · [Held-out reference ledger](../research-results/resolution64/study/diffusion-35000-review/reference-indices.csv)

![Held-out portraits above eight matched samples at 30,000 and 35,000 updates](figures/diffusion-35000-vs-30000.png)

| Setting | Inception MMD² | Coverage | Close feature pairs | Near-frontal shape error | Second probe shape error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real validation | | | 21 | 0.0326 | 0.0264 |
| 30,000 updates | 0.0080 | 0.875 | 90 | 0.0625 | 0.0312 |
| 35,000 updates | 0.0078 | 0.938 | 82 | 0.0538 | 0.0291 |

Both landmark models measured lower near-frontal error at 35,000. For other angles the main detector measured **0.0685 to 0.0960** on ten and nine eligible portraits, respectively. The separate probe stayed near **0.043** on seven and six. The cheek shading in pair 8 and the lower-face contour in pair 21 persist.

It recognised **11 of 20** original drawings. This panel uses distinct generated starting-noise indices for the two checkpoints and excludes the indices from the paired review. They give little evidence that the later portraits are harder to tell apart from original drawings.

To reproduce, draw 64 images per EMA with `--seed 350131 --steps 18 --device cpu`. Use `scripts.compare_anime_diffusion_checkpoints` with `--seed 350132 --features --lowpass-layout --secondary-probe "$probe" --source-both --source-disjoint` and the [reference exclusions](../research-results/resolution64/study/diffusion-35000-review/excluded-references.csv).

## Compare 37,500 updates on fresh noise

We drew 64 portraits each from the 35,000- and 37,500-update EMAs with seed `375031` and 18 CPU Heun steps. The same noise starts each pair. The median RGB change is **4.36 levels** out of 255 and the median after averaging 8 × 8 blocks is **3.12 levels**. [Per-pair pixel changes](../research-results/resolution64/study/diffusion-37500-review/paired-rgb-change.csv)

![Validation drawings followed by eight matched outputs at 35,000 and 37,500 updates](figures/diffusion-37500-vs-35000.png)

The mouths in pairs 4 and 19 change substantially. Glasses and partly covered eyes remain weak in pairs 14 and 15.

On this shared validation sample, Inception MMD² goes from **0.0108** to **0.0116**. Among 55 jointly eligible portraits, one iris-colour gap moves below the diagnostic threshold. Frontal layout error rises with the external detector and stays similar with the independent probe. Taken together, the measurements give little evidence of a general improvement. [Feature scores](../research-results/resolution64/study/diffusion-37500-review/features.csv) · [Eye crossings](../research-results/resolution64/study/diffusion-37500-review/eye-crossings.csv) · [Detector](../research-results/resolution64/study/diffusion-37500-review/anatomy.csv) · [Independent probe](../research-results/resolution64/study/diffusion-37500-review/probe-anatomy.csv)

For reproduction, use the previous comparison's options with draw seed `375031` and review seed `375032`, retaining the same five reference exclusions. The generator still uses the ordinary EDM objective at both checkpoints. The later checkpoint also serves as the parent for the [signed-edge continuation](#match-signed-edges-on-real-crops).

## Compare 40,000 updates on fresh noise

The 9.93-million-parameter model finished **40,000 updates** of 64 crops. We drew a new batch of 64 starting noises with seed `400031` and ran the 37,500- and 40,000-update EMAs through the same 18-step CPU solver. The median RGB change across the matched portraits was **3.49** levels out of 255.

![Held-out reference drawings above matched native portraits from the 37,500- and 40,000-update EMAs](figures/diffusion-40000-vs-37500.png)

The other sees only a subtle change in the iris highlight. Both see the same irregular eyelids or frames in several pairs.

| Measure | 37,500 updates | 40,000 updates |
| --- | ---: | ---: |
| Inception MMD² against validation ↓ | 0.0131 | 0.0129 |
| Feature recall ↑ | 0.484 | 0.391 |
| Feature coverage ↑ | 0.766 | 0.766 |
| Frontal shape error, external detector ↓ | 0.0564 | 0.0545 |
| Frontal shape error, separately trained probe ↓ | 0.0284 | 0.0291 |

The same 96 validation drawings anchor a separate one-call reconstruction comparison. At σ = 0.585, RGB error in the eye and mouth regions moves from **13.53 to 13.51** levels. Median eye displacement from the probe reading of the clean crop is **0.33 px** at both checkpoints to two decimal places. This longer run leaves both reconstruction and visible anatomy close on the evaluated inputs.

Use `ema-037500.pt` and `ema-040000.pt` with `--seed 400031 --count 64 --steps 18 --device cpu` in the sampler. The checkpoint comparator uses `--seed 400032 --features --lowpass-layout --source-both --source-disjoint` with the same five validation exclusions and the seed-29 probe.

## Change how much history the weights carry

The training loop keeps a moving average of the model parameters. At 27,500 updates the ramp gives a nominal half-life of about 88,000 training draws, or 1,375 updates with batch 64. In a separate ImageNet study, Karras et al. adjust the EMA after training and find that the preferred averaging length changes with the architecture and training phase. Their Figure 5 plots the quality effect across several lengths. [Karras et al., section 2.4 and Figure 5](https://openaccess.thecvf.com/content/CVPR2024/papers/Karras_Analyzing_and_Improving_the_Training_Dynamics_of_Diffusion_Models_CVPR_2024_paper.pdf)

We use the available snapshots from the same anime training run. One setting gives more mass to older steps by mixing three saved EMAs. Another gives more mass to the latest update by mixing the 27,500 EMA and its live weights. The control is the original EMA at 27,500. Each set of weights runs the same architecture once per denoiser call, with 35 calls for an 18-step draw.

```text
history blend  = (E_22500 + 2 × E_25000 + 4 × E_27500) / 7
live-weight mix = 0.75 × E_27500 + 0.25 × live_27500
```

`E_t` denotes the EMA saved at update `t`. For example, if a parameter is 0.20, 0.30 and 0.40 in the three snapshots, its history blend is about 0.343. The positive weights define an explicit mixture of the saved files. Each snapshot already averages earlier updates. [Blend implementation](../../scripts/blend_anime_diffusion_checkpoints.py)

![Eight matched noises with the original EMA and two alternative averages, with real anime faces above](figures/diffusion-27500-ema-blends.png)

On 64 fresh noises, the median RGB change from the original was **1.81** levels with the snapshot blend and **3.22** with the live-weight mix. The live-weight mix opened the mouth in column 8. Both mixes kept most of the original facial structure.

| Setting | Inception MMD² | Recall | Coverage | Close feature pairs |
| --- | ---: | ---: | ---: | ---: |
| Original EMA | 0.0083 | 0.438 | 0.938 | 83 |
| Three-EMA blend | 0.0088 | 0.438 | 0.938 | 95 |
| EMA with 25% live weights | 0.0081 | 0.453 | 0.906 | 81 |

The validation group had 21 close feature pairs. In both comparisons the number of large iris-colour gaps rose from two to four. Aperture flag totals stayed the same within each jointly eligible set. We retain the original EMA for later comparisons. The source hashes identify exactly which saved weights went into the two blends. [Feature table](../research-results/resolution64/study/diffusion-27500-ema-blends/distribution-summary.csv) · [Snapshot eye checks](../research-results/resolution64/study/diffusion-27500-ema-blends/snapshots/eye-crossings.csv) · [Live-weight eye checks](../research-results/resolution64/study/diffusion-27500-ema-blends/live/eye-crossings.csv) · [Snapshot provenance](../research-results/resolution64/study/diffusion-27500-ema-blends/snapshots/weights.json) · [Live-weight provenance](../research-results/resolution64/study/diffusion-27500-ema-blends/live/weights.json)

## Compare finer attention during decoding

The original denoiser uses attention at 16 and 8 pixels. We add one block at 32 pixels, after the first residual block at that decoder resolution. A query near one eye can read the features near the other eye or jaw while the spatial grid still retains finer detail. The weights depend on the current drawing. This mechanism can represent a turned face and asymmetric expression without a rule that mirrors either eye. [Wang et al., non-local blocks, §3](https://openaccess.thecvf.com/content_cvpr_2018/papers/Wang_Non-Local_Neural_Networks_CVPR_2018_paper.pdf#page=3)

At position `i`, attention assigns each position `j` a weight `softmaxⱼ(qᵢ · kⱼ / √d)`. The weighted sum of `vⱼ` passes through an output projection before it is added to the incoming feature. We set that projection to zero at initialisation and use an unscaled residual connection. The 66,304 added parameters give the starting EMA exactly the same output as the original architecture in the smoke test. The projection received finite, nonzero gradients on an Apple GPU.

Both continuations start at the 20,000-update EMA, run for 640 updates with the same eight-image batches and exclude the same reviewed non-face crops. It measures visible anatomy, feature coverage and repeated portraits alongside the training check. [Training script](../../scripts/train_anime_diffusion.py) · [Matched comparison](../../scripts/compare_anime_diffusion_checkpoints.py)

On the 64 paired samples, the median change was **0.066 RGB levels out of 255**. The largest per-image mean change was **0.161**. Both checkpoint variants flagged one iris gap and five aperture gaps on the same 51 eligible faces. Feature MMD was 0.01621 for the control and 0.01623 for the added block. The added projection learned a nonzero update, and its effect at this step budget stayed visually negligible. Several faults, including an implausible band around the eyes or a broken jaw, appear in both rows.

![Eight identical inputs with an ordinary decoder and the extra 32 px attention block](figures/diffusion-20000-attention32.png)

## Give the smallest feature maps more layers

The main 64 px model works with the whole face on its 8 × 8 grid. For example, the features for both eyes and the bottom of the jaw can be processed before the decoder puts their edges back on the larger grid. This pilot gives the 8 px stage four more residual blocks. We use Net2Net's principle of keeping the starting function when growing a trained network. [Chen, Goodfellow and Shlens, §2.3](https://arxiv.org/abs/1511.05641)

![The Net2Net figure shows how a larger network can inherit the smaller network's function](https://arxiv.org/html/1511.05641v4/net2networkflow.png)

*The second row in the authors' Figure 1 shows the approach used here. Grow a trained model and continue from its existing function. [Original figure](https://arxiv.org/html/1511.05641v4#S1.F1)*

```text
new features = incoming features + final_conv(residual_features)
initial final_conv weight and bias = 0
```

Each added block starts by returning its input. In an exact comparison of three noisy inputs at `σ = 0.1, 1, 8`, the two architectures returned the same RGB tensors on both CPU and Apple GPU. The final convolution of each added block already received a nonzero gradient. The model grows from **9,925,059** to **11,370,947** trainable parameters. The new blocks use zero dropout and their initialisation leaves the original random stream intact. This keeps the masks in the existing layers comparable during training. [Residual blocks](../../src/diffusion.py) · [Training entry point](../../scripts/train_anime_diffusion.py)

The two runs start from the same 32,500-update EMA. Each continues for 640 updates with 12 real portraits per batch. To reproduce, use `--from-ema "$ema_32500" --steps 640 --interval 320 --batch 12 --lr 1e-4 --warmup 40 --ema-halflife-kimg 5 --ema-rampup .15 --seed 352041 --device mps --precision bf16` and the [reviewed crop exclusions](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/training-exclusions.csv). Add `--bottleneck-blocks 4` to the deeper run. Draw 64 samples per arm from identical noise with `--seed 352042 --steps 18 --device cpu` and compare with `--compare-bottleneck --seed 352043 --features --lowpass-layout`. [Matched sampling](../../scripts/sample_anime_diffusion.py) · [Comparison](../../scripts/compare_anime_diffusion_checkpoints.py)

To see where the model learns, give both arms the same noisy held-out images. Group the clean faces by estimated head turn. Pool the predictions and targets into 8 × 8 grids to compare broad RGB arrangement. Subtract a bilinear expansion of each pooled grid from its image to measure errors and signal energy in the remaining detail. The landmark error checks eyes, nose, mouth and outline independently of RGB. Paired bootstrap intervals show whether changes are consistent within each pose and noise group. This reconstruction test has a known target, and the generated portraits give a separate check from pure noise. Run the reconstruction script with the original EMA, the ordinary continuation and the deeper continuation, using `--seed 352044 --bottleneck --landmark-probe "$probe" --device cpu`. [Reconstruction measurements](../../scripts/evaluate_anime_contours.py)

### Compare the deeper model with its starting point

The training previews use the same 64 noise tensors from seed `1234`, at 32,500 updates in the original run and after 640 further updates in the deeper run. The median per-image difference was **13.81 RGB levels** at native resolution and **10.43** after averaging 8 × 8 blocks. The changes extend to face arrangement and broad colour. [Per-image measurements](../research-results/resolution64/study/diffusion-32500-bottleneck-preview/paired-changes.csv)

We selected 24 of the matched previews and shuffled their sides with seed `352046`. The two checkpoints also differ by 640 updates, so this preview measures the combined effect of continuing training and adding depth. The matched ordinary continuation tests how much of the change comes from the additional blocks.

At the 320-update midpoint, the ordinary continuation had already changed the original preview by a median **14.63 RGB levels** across 64 images. The ordinary and deeper continuations at that midpoint differed by only **0.21 levels** on the same draws. The endpoints and fresh draws are a separate comparison. [Matched midpoint measurements](../research-results/resolution64/study/diffusion-32500-bottleneck-preview/matched-midpoint-summary.csv)

At the 640-update endpoint, the same fixed 64 preview inputs still differ by just **0.21 RGB levels** at the median and **0.79 levels** at most. The saved data, PyTorch CPU and Apple GPU random stream states match between both runs. These fixed previews show very little effect from the added depth at this update budget. [Endpoint preview measurements](../research-results/resolution64/study/diffusion-32500-bottleneck-preview/matched-endpoint-preview.csv) · [Training stream check](../research-results/resolution64/study/diffusion-32500-bottleneck-preview/training-streams-and-weights.json)

![The ordinary and expanded continuations on the same eight inputs after 640 further updates](figures/diffusion-32500-bottleneck-endpoint.png)

### Skip the extra blocks after training

Take the expanded checkpoint after 640 updates and bypass its four added blocks during sampling. Every other weight stays exactly as trained. We draw 24 new portraits from seed `352047` on CPU with 18 Heun steps and use the same noise for the original EMA, the expanded EMA and the bypassed version. To reproduce the bypass, load the expanded EMA and set `model.net.extra_middle = torch.nn.ModuleList()` before calling the sampler. The blocks have no skip outputs to the decoder, so an empty list acts as the identity at this stage. [Sampler and network](../../src/diffusion.py)

![Eight matched portraits from the original, expanded and bypassed checkpoints](figures/diffusion-32500-bottleneck-ablated.png)

| Comparison | Median RGB change | Median after 8 × 8 averaging |
| --- | ---: | ---: |
| Original to expanded | 14.42 | 9.61 |
| Original to bypassed | 14.03 | 9.51 |
| Expanded to bypassed | 0.25 | 0.14 |

Values are absolute changes on a scale of 0 to 255, averaged over the image then summarised across the 24 inputs. The independent landmark probe measured a median shift of **0.033 px** from bypassing the blocks. The lower two rows keep the same eye placement and shading. This test isolates the effect of using the new blocks at inference. Changes learned by the shared weights during the continuation are still present. [Matched measurements](../research-results/resolution64/study/diffusion-32500-bottleneck-preview/ablation/matched-summary.csv) · [Landmark shifts](../research-results/resolution64/study/diffusion-32500-bottleneck-preview/ablation/paired-changes.csv)

### Compare the endpoints on fresh noise

After 640 updates, both arms drew 64 new portraits from seed `352042`. The median change was **0.21 RGB levels** across the image and **0.14** after pooling into 8 × 8 blocks. Both arms flagged the same **three iris-colour gaps** and **five aperture gaps** on 49 jointly eligible faces. The reference set includes 64 held-out drawings.

![Held-out portraits and eight matched outputs from the ordinary and deeper continuations](figures/diffusion-32500-bottleneck-fresh.png)

Feature MMD² was **0.00614** for the ordinary continuation and **0.00612** for the expanded one. Coverage moved from **0.922 to 0.906**. In the reconstruction test, each of the three pose groups had 32 held-out portraits. At `σ = 3` the extra blocks lowered mean landmark error for left turns by **0.0028 px**, with a paired 95% interval from **0.0010 to 0.0047 px** lower. At `σ = 8` the right-turn error rose by **0.0045 px**, with an interval from **0.0023 to 0.0069 px** higher. Both differences are far smaller than one pixel. The remaining defects in the samples are visible with either architecture. [Feature scores](../research-results/resolution64/study/diffusion-32500-bottleneck-review/features.csv) · [Reconstruction intervals](../research-results/resolution64/study/diffusion-32500-bottleneck-review/reconstruction/paired-effects.csv) · [Ordinary training log](../research-results/resolution64/study/diffusion-32500-bottleneck-review/ordinary-training.csv) · [Expanded training log](../research-results/resolution64/study/diffusion-32500-bottleneck-review/expanded-training.csv)

## Compare whole-face features during training

A dark edge can be a useful eyelid or a stray mark across the nose. A pixel error measures a difference where the mark falls. A frozen face denoiser can also compare surrounding features. Lin and Yang use the middle of a frozen diffusion network as a perceptual feature extractor. Their examples below come from Stable Diffusion with the two training objectives and no sampling guidance. [Diffusion Model with Perceptual Loss, Figures 1 and 6](https://arxiv.org/html/2401.00110v7)

| Pixel-based objective in the paper | Self-perceptual objective in the paper |
| --- | --- |
| ![Human portrait from the paper's pixel-based diffusion model](https://arxiv.org/html/2401.00110v7/Banner/a_handsome_man_original.jpg) | ![Human portrait from the paper's self-perceptual diffusion model](https://arxiv.org/html/2401.00110v7/Banner/a_handsome_man_sp.jpg) |

*Lin and Yang, Figure 1, first prompt. [Original figure](https://arxiv.org/html/2401.00110v7) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0)*

Our teacher is a frozen copy of the 27,500-update anime EDM. Both continuations start from the same weights and train on the same 512 batches of 12 crops. For each clean portrait `x`, its noisy version `u`, and the trainable model's prediction `x̂`, the teacher sees the midpoint of each path at noise level `σ/2`. We add the feature error to ordinary EDM training. The paper samples a second time step and replaces its original loss.

```text
u = x + σ ε
real path      = (u + x) / 2
predicted path = (u + x̂) / 2
training loss  = EDM loss + 8 × mean squared difference of frozen midblock features
```

The paths share the same noisy starting portrait. Their difference is half of `x̂ − x`. The teacher's feature tensors have an 8 × 8 spatial grid. On eight calibration crops spanning σ values from 0.05 to 3, the weighted term gave a gradient norm about 11% of the EDM term's norm with respect to the predicted image. On the same tests a perfect prediction gives zero feature error. The ordinary inference path produced identical tensors before and after exposing the midblock. [Loss implementation](../../src/diffusion.py) · [Trainer](../../scripts/train_anime_diffusion.py)

### Move the same mark to a different location

We add the same dark stroke in two places on each of 96 held-out drawings. The first position is between the eyes. The second is eight pixels lower. We use the smaller available darkening range at the two locations to keep both edits in gamut. The pixel change has the same per-image RGB RMS in both locations, averaging 9.90 on the 0–255 scale. We then read the frozen feature error with the same noise at σ = 0.5.

![The same dark stroke between the eyes and eight pixels lower on matched validation portraits](figures/diffusion-27500-perceptual-marks.png)

The mean feature error was **0.000590** between the eyes and **0.000865** lower down. The mean paired difference was −0.000275, with a 95% bootstrap interval of −0.000349 to −0.000203. In this probe the perceptual feature responds less strongly to the line between the eyes. Some marks there resemble a glasses bridge. The result measures sensitivity to two artificial placements. A separate visual review tests whether fewer obvious artifacts are present in fresh generations. [Paired scores](../research-results/resolution64/study/diffusion-27500-perceptual-marks/paired-scores.csv) · [Summary](../research-results/resolution64/study/diffusion-27500-perceptual-marks/summary.csv) · [Probe script](../../scripts/probe_anime_perceptual.py)

### Compare the drawings after fine-tuning

Both 512-update runs ended with identical data and dropout random streams. In reconstruction at σ = 0.5, the feature error moved from **0.000672 to 0.000669** on 96 held-out crops. The 95% interval for the paired change was −0.0000082 to 0.0000015. RGB and edge errors changed by less than 0.01 levels. [Denoising readings](../research-results/resolution64/study/diffusion-27500-perceptual-review/denoising-summary.csv) · [Paired effects](../research-results/resolution64/study/diffusion-27500-perceptual-review/paired-effects.csv)

![Real reference faces and eight matched pairs drawn by the uniform and feature-matched continuations](figures/diffusion-27500-perceptual.png)

On 64 new inputs, the median RGB change from the ordinary training arm was **3.49** levels. Across the two reads of 24 pairs, they recorded **45 ties** and **three preferences for uniform EDM**. Broken glasses still appear in pair 18. Among 48 jointly eligible portraits, aperture flags rose from **three to seven**, with four new flags and a paired exact p-value of 0.125. Both groups had zero iris-colour flags on these eligible portraits.

Inception MMD² improved from 0.0178 to 0.0151 and coverage rose from 0.719 to 0.828. Recall fell from 0.516 to 0.406, and close feature pairs increased from 33 to 53, with 21 in the validation group. The eye and blind checks give little reason to prefer this perceptual continuation for facial quality. We keep the uniform model as the reference on this draw. [Feature table](../research-results/resolution64/study/diffusion-27500-perceptual-review/features.csv) · [Close pairs](../research-results/resolution64/study/diffusion-27500-perceptual-review/repetition.csv)

## Match the contour contrast

The source reviews often find smudged borders near lips, cheeks and hair. We test a loss on the size of luminance changes between neighbouring pixels. Mathieu et al. used a gradient-difference loss to address blurred video predictions. Here the paired target is the actual clean portrait during denoising. [Mathieu, Couprie and LeCun, Section 2.3](https://arxiv.org/pdf/1511.05440#page=4)

Let `Y` be luminance and `ΔₓY` and `ΔᵧY` the differences between adjacent pixels. We average `abs(abs(ΔY_pred) − abs(ΔY_real))` over the two directions. If a real edge changes intensity by 0.8 and the predicted edge changes by 0.2, the error for that pixel pair is 0.6. We add this loss with weight 0.5 only at `0.06 ≤ σ ≤ 0.5`, where the noisy input still carries structure. The two 640-update continuations start from the same 17,500-update EMA and use identical random inputs, augmentation and reviewed data exclusions. [Loss implementation](../../src/diffusion.py) · [Training code](../../scripts/train_anime_diffusion.py)

To test reconstruction, we add the same noise to each of 96 held-out portraits and measure both continuations and the original EMA at four noise levels. We measure error on all gradients and record whether the model underestimates contrast at the real edges. Low-gradient regions supply a check for texture added to areas that were smooth. The paired intervals come from resampling portraits, so every bootstrap draw preserves the three estimates for each portrait. Then we use fresh noise and blinded visual pairs to see how the training change affects new portraits. [Paired contour evaluation](../../scripts/evaluate_anime_contours.py)

![True-edge contrast error and paired differences for three denoisers on 96 held-out drawings](figures/diffusion-17500-contour-reconstruction.png)

At `σ = 0.5` the uniform continuation underestimated real edges by 15.04 intensity levels. The contour loss recovered **0.073** levels of that gap, with a 95% paired interval from **0.067 to 0.080**. The original EMA retained **0.263** more levels of contrast than the contour continuation at this noise level. All values use an intensity scale from 0 to 255. The plot shows the absolute error on the left and the effect at a finer scale on the right. The two continuations ended with identical random states for noise, data and dropout. [Denoising summary](../research-results/resolution64/study/diffusion-17500-contour-reconstruction/denoising-summary.csv) · [Paired effects](../research-results/resolution64/study/diffusion-17500-contour-reconstruction/paired-effects.csv)

![Eight matched noise inputs drawn by the parent checkpoint and the two contour-loss continuations](figures/diffusion-17500-contour-draws.png)

On 64 new noise inputs, the median absolute RGB change between the two continuations was **0.22** intensity levels. In the 16 matched parent draws, the continuation itself changed a median of roughly **13** levels. The parent's eyes and mouths can look different after the extra training. The two continuations give almost the same drawing, including unclear lips and fused glasses on some inputs. This run gives little reason to choose the contour continuation over the uniform one.

Squared Inception MMD moved from **0.0107 to 0.0106**. Each continuation had 103 close feature pairs, compared with 21 in the validation sample. Both had three large eye opening gaps on 49 jointly eligible portraits. The iris screen flagged three uniform draws and four contour draws. I visually screened the 64 held-out references for usable faces. [Feature metrics](../research-results/resolution64/study/diffusion-17500-contour-matched-review/features.csv) · [Close pairs](../research-results/resolution64/study/diffusion-17500-contour-matched-review/repetition.csv) · [Eye checks](../research-results/resolution64/study/diffusion-17500-contour-matched-review/eye-crossings.csv)

## Make fine drawing errors count during training

Imagine shifting a one-pixel eyelid down a row. Its edge can remain equally dark, while the pupil now looks in a different direction. The earlier contrast loss checks the size of intensity changes. This experiment also measures their sign and spatial position. WaveFace uses a two-level Haar decomposition to separate face structure from details for restoration. WaveDiff uses low and high frequencies as part of its generation architecture. We borrow the decomposition and apply it to the error made by the existing RGB denoiser. [Miao et al., section 3](https://arxiv.org/html/2403.12760v1#S3) · [Phung et al., WaveDiff](https://arxiv.org/abs/2211.16152)

![WaveFace shows low- and high-frequency bands in two levels of a face restoration system](https://arxiv.org/html/2403.12760v1/framework.png)

*Figure 2 from Miao, Deng and Han. WaveFace restores the bands with different modules. In this study, the denoiser predicts RGB and the Haar bands appear in the loss. [Original figure](https://arxiv.org/html/2403.12760v1#S2.F2)*

For each colour channel, let `a,b` be the top row of a 2 × 2 residual block and `c,d` the bottom row. The residual is the estimated clean image minus the target image.

```text
coarse value       = (a + b + c + d) / 2
left–right detail  = (a − b + c − d) / 2
top–bottom detail  = (a + b − c − d) / 2
diagonal detail    = (a − b − c + d) / 2
```

A block with rows `[0, 1]` and `[0, 1]` has left–right detail −1. Swap its sides and that coefficient becomes +1. The repeated transform on the coarse values captures contrast across 4 × 4 blocks. Squaring and summing all coefficients conserves the original squared error. We add twice the contribution of the two detail levels at `0.06 ≤ σ ≤ 0.5`, so those directions receive three times the ordinary weight in that interval. The two-level coarse coefficients retain their ordinary weight. [Haar transform](../../src/haar.py) · [Training loss](../../src/diffusion.py)

A fixed positive weighting of squared errors still has the conditional mean as its optimum when the model can represent any function. The test asks how a finite network spends its limited updates. Both arms start from the 30,000-update EMA and train on the same 512 batches of 12. We measure the reconstruction at fixed noise, then draw fresh portraits with the ordinary 18-step solver. For a separate geometry check, we average adjacent 2 × 2 pixels and enlarge the 32 px result to the detector's input size. Every group receives the same filter, including validation drawings. That check reduces the influence of sharp textures on the detector.

The final runs had matching saved training and dropout random streams. On 96 held-out portraits at `σ = 0.5`, the fine Haar RMSE moved from **13.871 to 13.860** coefficient levels on the rescaled RGB units. The paired improvement was **0.0103**, with a 95% bootstrap interval from **0.0065 to 0.0140**. Coarse detail RMSE improved by **0.0124**. Both models underestimated reference edge strength, by **14.950** levels for ordinary training and **14.981** for Haar. [256-update reconstruction](../research-results/resolution64/study/diffusion-30000-wavelet/reconstruction-256/denoising-summary.csv) · [512-update reconstruction](../research-results/resolution64/study/diffusion-30000-wavelet/reconstruction-512/denoising-summary.csv) · [Paired effects](../research-results/resolution64/study/diffusion-30000-wavelet/reconstruction-512/paired-effects.csv)

![Held-out faces above eight matched ordinary and Haar continuation samples](figures/diffusion-30000-wavelet.png)

Across 64 fresh inputs, the median absolute RGB change was **2.15** levels. The ordinary version has cleaner green irises in that example. The deformation around the glasses in pair 21 persists in both.

| Setting | High-band luminance power | Near-frontal layout error, native | Near-frontal layout error, low pass | Inception coverage | Close feature pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real validation | 10.87% | 0.0309 | 0.0425 | | 21 |
| Ordinary continuation | 9.68% | 0.0544 | 0.0487 | 0.859 | 82 |
| Haar continuation | 9.81% | 0.0568 | 0.0497 | 0.813 | 91 |

Haar raised the share of luminance power in the 0.25 to 0.50 cycles-per-pixel band by **0.13 percentage points** on this set. Both continuations had one matched iris-colour flag and two matched aperture flags among 51 jointly eligible pairs. Inception MMD² was **0.0113** for both to four decimal places. The near-frontal layout error after the low pass remained higher than the validation value, and the number of visible near-frontal faces dropped from 46 to 44. We keep ordinary training as the quality reference. [Spectrum](figures/diffusion-30000-wavelet-spectrum.png) · [Native layout](../research-results/resolution64/study/diffusion-30000-wavelet/anatomy.csv) · [Low-pass layout](../research-results/resolution64/study/diffusion-30000-wavelet/lowpass-anatomy.csv) · [Eye crossings](../research-results/resolution64/study/diffusion-30000-wavelet/eye-crossings.csv) · [Features](../research-results/resolution64/study/diffusion-30000-wavelet/features.csv)

## Match signed edges on real crops

The [paired StyleGAN readout trial](08-face-generators-and-transfer.md#train-on-signed-edges) recovered some eyelid lines by comparing the position and direction of luminance changes. EDM predicts a clean drawing at each noise level. We apply the same weighted signed-edge error to that prediction for inputs with `0.06 ≤ σ ≤ 0.5`. At that stage, enough of the portrait is already visible to supervise local line placement. The EDM reconstruction loss still operates at every noise level. [EDM preconditioning](https://arxiv.org/abs/2206.00364) · [Ma et al., gradient supervision](https://arxiv.org/html/2003.13081#S3.SS3)

```text
loss = EDM loss + 0.5 × mean over portraits(inside noise interval × signed edge error)
```

The edge term compares the horizontal and vertical differences in the centre 48 × 48 pixels. Its per-portrait weighted average emphasises strong reference edges. The direction matters. A line going from light to dark has a negative signed difference, and the reverse has a positive difference. On 12 validation portraits using the 35,000-update EMA, the chosen weight makes the median norm of the extra loss gradient about **28%** of the EDM loss gradient at `σ = 0.2` and **54%** at `σ = 0.5`, measured with respect to the predicted RGB image. The selection uses validation seed `375039` and Gaussian noise seed `375040`. Both ratios round to the same values on the 37,500-update parent. With all noise levels outside the interval, the two objectives give identical loss values in a controlled check. [Initial calibration](../research-results/resolution64/study/diffusion-signed-edge-calibration/calibration-35000.csv) · [Parent calibration](../research-results/resolution64/study/diffusion-signed-edge-calibration/calibration-37500.csv) · [Shared edge loss](../../src/face_edges.py)

Start both arms from the 37,500-update EMA. Use the same screened Kaggle training crops, seed `375041`, 512 updates, batch 12, and the continuation settings below. Set `--signed-edge-weight 0.5` for the second arm. The matched generated samples use the same latent noise and Heun solver. The held-out reconstruction check also measures edge alignment across noise levels. [Training script](../../scripts/train_anime_diffusion.py) · [Generated comparison](../../scripts/compare_anime_diffusion_checkpoints.py) · [Reconstruction evaluation](../../scripts/evaluate_anime_contours.py)

### Check eyes and mouths separately

A full-crop edge score can improve through hair and background alone. The reconstruction check also measures the signed edge error inside each eye box and the mouth box. We pad the existing landmark boxes by three pixels and intersect them with the same central 48 × 48 crop. An edge contributes when both its pixels lie inside a box. Boxes come from the clean validation drawings and are shared across all model predictions. This gives both arms the same locations to reconstruct. [Box definitions](../../src/unet_heatmaps.py) · [Anime landmark detector](https://github.com/hysts/anime-face-detector)

![Two validation drawings with separate boxes for the eyes and mouth at two estimated head angles](figures/edm-signed-edge-regions.png)

*The dashed border marks the area used by the training loss. The coloured boxes mark the regions used in this evaluation. The second face can have a smaller, partly hidden eye.*

The regional table groups images by the horizontal pose proxy calculated from the nose and cheek landmarks after aligning the eye line. We report near-frontal faces at `|pose| ≤ 0.2`, other angles and uncertain geometry separately. The proxy uses image-space ratios. Each eye's prediction is compared with its own reference, so a deliberate wink or a smaller far eye can satisfy the measurement. [Pose calculation](../../src/face_balance.py)

### Compare the RGB control with its parent

The 512 extra EDM updates draw from 13,469 screened training crops. We sampled the control and its parent with the same 64 latent inputs, seed `375042` and 18 CPU Heun steps. The median RGB change is **13.76 levels** on the 0–255 scale. They disagreed on the pair where eyeglasses and an occluded eye compete for the same space.

On the common validation reference, squared Inception MMD is **0.0237** for the 37,500-update parent and **0.0239** for the control. Four of 48 jointly eligible portraits cross above the iris-colour diagnostic threshold. Both arms show roughly comparable anatomy in the paired review, with changes in colour, eyes and expression on particular draws. These figures provide a baseline for the signed-edge arm at the same continuation budget. [Feature metrics](../research-results/resolution64/study/diffusion-37500-signed-edge/parent-control/features.csv) · [Eye diagnostic](../research-results/resolution64/study/diffusion-37500-signed-edge/parent-control/eye-crossings.csv)

### Check reconstruction halfway through training

At 256 updates we reconstructed the same 96 real validation crops with both continuations and the parent. The set contains 76 near-frontal crops and 20 other angles. For the comparison below we subtract the RGB control's error from the contour arm's error for each crop. The intervals are paired bootstrap intervals over these crops. All differences use the 0–255 luminance scale. [Validation ledger](../research-results/resolution64/study/diffusion-37500-signed-edge/reconstruction-256/validation-crops.csv) · [Paired effects](../research-results/resolution64/study/diffusion-37500-signed-edge/reconstruction-256/paired-effects.csv)

At `σ = 0.5`, the weighted signed-edge error in the centre crop fell by **0.0280** levels, with a 95% interval from **0.0245 to 0.0315** levels of improvement. The mouth's unweighted signed-edge error fell by **0.0122** levels. Both eye intervals include zero at every tested noise level. The midpoint training preview shows a median RGB change of **0.44** levels over 64 fixed-noise samples. These measurements describe an intermediate checkpoint. [Pose summaries](../research-results/resolution64/study/diffusion-37500-signed-edge/reconstruction-256/regional-summary.csv)

### Compare the completed continuations

Both arms completed 512 updates and saw 6,144 training draws each. Their saved data, CPU and GPU random states match. Reconstruction uses the same 96 validation crops and the same noise as the midpoint comparison. The original EMA's reconstruction measurements are identical across the two runs. At `σ = 0.5`, the centre error improves by **0.0302** levels out of 255 and the mouth error improves by **0.0162**. The left eye improves by **0.0063** levels, with the interval ending very close to zero. The right-eye interval includes zero. [Training match](../research-results/resolution64/study/diffusion-37500-signed-edge/training-match.json) · [Paired effects](../research-results/resolution64/study/diffusion-37500-signed-edge/reconstruction-512/paired-effects.csv) · [Pose summaries](../research-results/resolution64/study/diffusion-37500-signed-edge/reconstruction-512/regional-summary.csv)

![Error changes at four noise levels for the centre crop, each eye and the mouth at 256 and 512 updates](figures/edm-signed-edge-reconstruction.png)

*Below zero means the signed-edge model made a smaller error than the RGB control. Bars show paired 95% bootstrap intervals. The centre crop uses weighted errors and the regions use unweighted errors. Each plot uses its own vertical scale.*

The 64 fresh generated pairs use seed `375042` and 18 CPU Heun steps. The median RGB change from the control is **0.40 levels**, with **0.18** after averaging 8 × 8 blocks. Neither eye diagnostic crosses its threshold in any of the 52 jointly eligible pairs. Squared Inception MMD changes from **0.0239** to **0.0235** on the common validation reference. The same missing structures around mouths and occluded eyes remain visible. The ordinary EDM remains the reference for generated face quality.

![Validation portraits above the RGB control and signed-edge continuation on the same eight latent inputs](figures/edm-37500-signed-edge.png)

For the final generated comparison, sample both 512-update EMAs with `--seed 375042 --steps 18 --count 64 --device cpu`. Run the comparison with `--compare-signed-edge-loss --seed 375044 --features --lowpass-layout` and the same five validation exclusions used in the checkpoint study. Use `scripts.evaluate_anime_contours --signed-edge --seed 375043 --device cpu` with the 37,500-update parent and both continuation EMAs to reproduce reconstruction.

## Learn from the denoiser's own reconstruction errors

A faded eyelid in a model output can be hard to distinguish from a soft line in the source drawing. A real illustration gives us an answer to check. Add noise to that illustration, let the frozen EDM draw its best estimate, and use the intact drawing to teach a second, smaller network what the first one lost. DnCNN motivates learning an RGB residual. GFP-GAN compares facial components separately in its restoration objective. The earlier masked redraw gave the denoiser a missing region. This refiner sees the existing pixels and learns a bounded update near the eyes and mouth. [DnCNN](https://arxiv.org/abs/1608.03981) · [GFP-GAN, §3.3](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_Towards_Real-World_Blind_Face_Restoration_With_Generative_Facial_Prior_CVPR_2021_paper.pdf)

![The GFP-GAN authors compare several human portrait restoration methods](https://xinntao.github.io/projects/GFPGAN_src/gfpgan_teaser.jpg)

*Examples from the GFP-GAN project. Compare the outlines of the eyes and mouths with the low-quality inputs at left. These are human-photo restoration results. [Original figure](https://xinntao.github.io/projects/gfpgan)*

```text
input image  y = D_37500(x + σ ε, σ)
mask         m = max(left-eye map, right-eye map, mouth map)
prediction   r = clip(y + 0.35 × m × tanh(refiner(y, maps)), −1, 1)
loss          = masked MAE(r, x) + 0.65 × masked MAE of RGB gradients
```

The refiner has **30,771 trainable weights**. Its full-resolution path sees thin lines. A path pooled to 16 × 16 supplies nearby context before the paths join. If the input intensity is 0.20, the mask is 0.6 and the hyperbolic tangent returns 0.5, the update raises the intensity to 0.305. Where the mask is zero, the original pixel stays exact. Each training batch mixes nine reconstructed inputs with three intact drawings to teach the refiner to preserve useful detail.

The CPU run uses 1,024 screened training crops and 96 separate validation crops, with independently drawn `σ` values in `[0.15, 0.55)`. The paired training and validation masks come from the original crop landmarks. For the generated portraits, the landmark detector sees only the generated image. Each region requires confidence of at least 0.5 on average and a valid face pose. A turned face or wink keeps its own geometry throughout training. [Refiner](../../src/portrait_components.py) · [Experiment script](../../scripts/study_anime_component_refiner.py)

```bash
python -m scripts.study_anime_component_refiner "$ema_37500" "$portraits_375042" \
  --seed 375091 --out "$refiner_out" \
  --reviewed-exclusions docs/research-results/resolution64/study/diffusion-25000-adversarial-light-review/training-exclusions.csv
```

Use the ordinary 64-image archive from the signed-edge study, drawn with seed `375042`, as `portraits_375042`.

### Equal weighting leaves the generated portraits unchanged

On the 96 validation reconstructions, the component RGB MAE is **9.69574** before the refiner and **9.69572** after it. All **64** generated portraits stay identical after conversion to 8-bit RGB. The confidence screen allows both eye boxes on all 64 draws and the mouth box on 61. The zero visible effect comes from the learned update.

We repeat the run with `--identity-weight .05`. This multiplies the loss of the three intact drawings by 0.05 and leaves the losses of reconstructed inputs at 1. Both runs use the same examples, noise draws, initial parameters and 384 training updates. This checks whether giving intact inputs less weight releases the learned correction.

### A lighter identity loss makes only a small correction

On the same 96 reconstructions, component RGB MAE drops from **9.6957 to 9.6703**. The mouth alone moves from **5.3192 to 5.2900** and the left eye from **10.5059 to 10.4815**. Each number is a weighted mean within the component masks, in 8-bit RGB levels. On intact validation drawings, the edit changes those pixels by an average of **0.4293** levels. Under equal training weights the corresponding change is **0.0015**.

![Original anime validation crops above their EDM reconstructions and the locally refined images](figures/diffusion-37500-component-refiner-validation.png)

The median RGB change across the 64 generated pairs is **0.0673** levels over the whole image. The largest change to any one channel is **6** levels. Every pixel outside the eye and mouth boxes stays exact. In the sample panel, the eye partly covered by hair in column 7 remains indistinct, and the unequal eyelid contours in column 4 remain. The training objective detects a small reconstruction gain on known crops alongside little visible change on generated faces.

![Eight ordinary native anime outputs above the same images after the local refiner](figures/diffusion-37500-component-refiner-generated.png)

The two runs share their validation crops and noise values. The validation boxes come from the clean originals, while the generated boxes come from the detector on the generated output.

## When do the eyes take shape?

The refiner saw only the completed face. Replay the same 18 Heun steps to see when the denoiser starts producing a particular eye, smile or shadow. At a noise level visited twice by Heun, record the last clean RGB estimate. This is the estimate on the corrected state from which the next step starts. The replay matches all 32 first outputs of the original archive pixel for pixel. [EDM, Algorithm 1](https://arxiv.org/abs/2206.00364) · [Trace script](../../scripts/trace_anime_diffusion.py)

![Eight native portraits at four stages of diffusion and at the final output](figures/diffusion-37500-trajectory.png)

*Eight inputs from the seed 375042 run. Each column follows one output from an early clean estimate to the final 64 px image.*

At `σ = 3.26`, the pose and broad layout are already visible. At `σ = 0.59`, the partly covered eye in column 3 and the uneven mouth in column 5 closely resemble the final drawing. The remaining steps add line contrast and small details. The probe estimates a median eye-landmark displacement from the final image of **0.75 px** at 3.26, **0.17 px** at 0.59 and **0.05 px** at 0.14. Median RGB changes remaining at the same levels are **19.23**, **6.07** and **2.45**. These landmarks come from a separately trained probe. Its validity flag checks geometry and can pass smooth estimates. The displacements measure agreement with the final image, which can itself contain a defect. [Measurements over all 18 levels](../research-results/resolution64/study/diffusion-37500-trajectory/trajectory.csv)

The noise standard deviation also gives a way to compare stages across schedules. With the EDM design value `σ_data = 0.5`, the nominal `SNR = (0.5 / σ)²` is about 0.02 at 3.26, 0.73 at 0.59 and 12.8 at 0.14. Choi et al. use SNR-dependent weighting to give higher priority to learning perceptually rich content at intermediate noise levels. Our trace suggests treating the texture added at the end and the face geometry decided earlier as separate targets. It does not establish which loss weighting would improve the anime model. [Perception Prioritized Training, §§3–4](https://openaccess.thecvf.com/content/CVPR2022/html/Choi_Perception_Prioritized_Training_of_Diffusion_Models_CVPR_2022_paper.html)

```bash
python -m scripts.trace_anime_diffusion "$ema_37500" "$portraits_375042" \
  --probe "$probe_seed29" --out "$trace_out"
```

## Give noisier training inputs more weight

On the traced portraits, the denoiser can still redraw outlines at medium noise. Very late estimates already share most of their geometry with the finished face. Choi et al. increase the relative emphasis on noisier inputs via a function of signal-to-noise ratio (SNR). We apply their weighting idea to the EDM RGB reconstruction loss, using the same noise draws as ordinary training. [P2 weighting, §4](https://openaccess.thecvf.com/content/CVPR2022/html/Choi_Perception_Prioritized_Training_of_Diffusion_Models_CVPR_2022_paper.html) · [EDM, Table 1](https://arxiv.org/abs/2206.00364)

```text
SNR(σ)       = (0.5 / σ)²
priority(σ)  = (1 + SNR(σ))^(−γ)
multiplier   = priority(σ) / mean(priority in this batch)
RGB loss     = mean(multiplier × ordinary weighted EDM error)
```

With γ = 0.5 and four noise values 0.08, 0.30, 0.59 and 2.00, the multipliers are 0.263, 0.856, 1.269 and 1.613. Their mean is 1. This keeps the average extra multiplier fixed. The original EDM error and its gradients remain unchanged at γ = 0. [Loss implementation](../../src/diffusion.py)

![Bar chart comparing the allocation of sample multipliers by noise band for ordinary EDM and P2-inspired training](figures/diffusion-p2-noise-priority.png)

*A simulation of 4,096 batches of 16 noise draws with the ordinary EDM distribution and seed `400050`. The bars show shares of the extra multipliers across bands. The shares do not include the original EDM loss weight or the observed reconstruction error. [Allocation table](../research-results/resolution64/study/diffusion-40000-p2/noise-allocation.csv)*

Between σ = 0.3 and 2, the share of sample multipliers rises from **44.29% to 63.41%**. The fraction of the training crops drawn in those bands stays the same. Normalising the multipliers leaves room for gradients to change in size as well as direction. The experiment checks anatomy and linework separately, including eyes partly covered by hair or frames. A two-way sampling handoff around σ = 0.59 can test which segment contributed to a visible change.

The two continuations start from the same 40,000-update EMA and each use 1,024 updates of 16 screened anime crops. They differ in `--p2-gamma`, 0 for ordinary EDM and 0.5 for the new loss. Use the same split, five validation review exclusions and solver for both. The training ledger supplies the final four training exclusions.

```bash
python -m scripts.train_anime_diffusion --from-ema "$ema_40000" --out "$run" \
  --p2-gamma "$gamma" --steps 1024 --interval 512 --batch 16 --lr 1e-4 --warmup 64 \
  --ema-halflife-kimg 8 --ema-rampup .15 --seed 400051 --device mps --precision bf16 \
  --reviewed-exclusions "$screened_training_ledger"
```

Draw each saved EMA using `--seed 400052 --count 64 --steps 18 --device cpu`. For the paired review use `--compare-p2-loss --seed 400053`.

### Measure the starting model at six noise levels

The unconditional turn-by-turn trace compares against the final sample, which can have its own errors. Here the 37,500-update EMA has a clean drawing for comparison. On each of the 96 fixed validation crops, we add the same Gaussian noise array at six strengths and record one denoiser call per strength. There is no reverse sampling loop. The masks come from the original drawing. The landmark probe compares each reconstruction with its own reading of the clean drawing. [Fixed validation crops](../research-results/resolution64/study/diffusion-37500-component-refiner/val-inputs.csv)

![Eight clean validation crops and their one-call reconstructions from six noise levels](figures/diffusion-37500-noise-reconstructions.png)

At σ = 0.585 the mean RGB error in the eye and mouth boxes is **13.53** levels and median eye displacement is **0.33 px**. At σ = 1.9 these rise to **25.41** levels and **0.85 px**. In column 3 at 1.9, the model invents a dark shape where the clean illustration has hair over an eye. This panel lets us track whether a loss change improves the position of features and keeps the original drawing's edges and coverage. [Raw measurements](../research-results/resolution64/study/diffusion-40000-p2/starting-noise-audit.csv)

```bash
python -m scripts.audit_anime_diffusion_noise "$ema_37500" \
  --probe "$probe_seed29" --seed 400054 --out "$noise_audit" \
  --validation-inputs docs/research-results/resolution64/study/diffusion-37500-component-refiner/val-inputs.csv \
  --reviewed-exclusions "$screened_training_ledger"
```

### Compare the two midpoints

We repeated the same 96-crop reconstruction test with both 512-update EMAs. At σ = 0.585 the mean RGB error in the eye and mouth boxes was **13.544** levels with ordinary EDM and **13.552** with P2. Median eye displacement was **0.330** and **0.332 px**, respectively. At σ = 1.9 it was **0.922** and **0.928 px**. RGB, signed gradients and coarse RGB errors moved by less than 0.022 levels at all six noise strengths. [Midpoint measurements](../research-results/resolution64/study/diffusion-40000-p2/midpoint-noise-audit.csv)

![The same eight fixed training preview inputs after 512 ordinary and P2 updates](figures/diffusion-40000-p2-midpoint.png)

*Fixed training previews use seed `1234`. Across all 64 pairs, the median absolute RGB difference was 3.33 levels out of 255. In the eighth column the cheek and mouth contours remain uneven in both rows. These previews precede the separate inference draws from seed `400052`. [Per-portrait changes](../research-results/resolution64/study/diffusion-40000-p2/midpoint-preview-pixel-change.csv)*

### Check the completed reconstructions

Both runs completed 1,024 updates and their saved data, noise and accelerator random states matched. We repeated the 96-crop audit with both continuations and the shared 40,000-update starting checkpoint. At σ = 0.585 the median eye displacement was 0.330 px for ordinary EDM and 0.332 px for P2. At σ = 1.9 the same values were 0.939 and 0.945 px. The largest absolute change in eye displacement across the six levels was under 0.007 px. These single-call results show little evidence that P2 improved the geometry of the estimated clean drawings in the tested noise range. [Completed audit](../research-results/resolution64/study/diffusion-40000-p2/endpoint-noise-audit.csv)

### Check the finished portraits on new noise

The 64 fresh pairs differ by a median **3.00** RGB levels. Among the **54** portraits that passed the eye checks in both draws, the same two pairs of eyes exceeded the iris-colour threshold and the same two exceeded the aperture threshold. Look at the glasses in column six below and the eyes in column eight. Both issues remain visible.

Squared Inception MMD against the same 64 held-out drawings moved from **0.0095 to 0.0103**. Feature recall fell from **0.531 to 0.469**, while coverage rose from **0.891 to 0.922**. These small-sample measures capture different aspects of the feature distribution. [Feature table](../research-results/resolution64/study/diffusion-40000-p2/features.csv) · [Reference IDs](../research-results/resolution64/study/diffusion-40000-p2/reference-indices.csv)

We also drew the first 32 noises with two split schedules. In one, P2 draws while σ ≥ 0.585 and ordinary EDM finishes. In the other, ordinary EDM draws until that point and P2 finishes. Both continuations trained across the full noise distribution. eDiff-I trains specialised denoisers for different stages. [eDiff-I, §2.2](https://arxiv.org/abs/2211.01324)

![Eight matched 64 px portraits drawn with ordinary EDM, P2, P2 early and P2 late](figures/diffusion-40000-p2-handoff.png)

The early switch comes within **0.39** median RGB levels of using P2 throughout, compared with **2.62** from ordinary sampling on those inputs. The late switch comes within **0.39** levels of ordinary EDM. The changes from reweighting mostly arise before the switch point. The paired reconstruction and visual reviews give little evidence of an anatomy gain from that change. We retain ordinary EDM. [Per-portrait differences](../research-results/resolution64/study/diffusion-40000-p2/handoff-per-portrait.csv)

Run `scripts.sample_anime_diffusion` with `--guide "$other_ema" --guidance 0 --guidance-interval .585 inf --count 32 --seed 400052 --steps 18 --device cpu`. Here a zero guidance weight selects the other EMA inside the interval. For P2 early, pass the ordinary EMA as the main checkpoint. For P2 late, swap the checkpoint paths. The first 32 inputs are identical to the corresponding 64-draw inputs.

## Keep the pose and correct the later drawing

The 15,000- and 17,500-update denoisers can both see the same landmark heatmaps `H`. Where the two predictions differ, we add half of their difference to the later prediction. For example, a channel with predictions 0.5 and 0.6 becomes 0.65. In symbols the rule is `D₁₇₅₀₀,H + 0.5 × (D₁₇₅₀₀,H − D₁₅₀₀₀,H)` at `0.06 ≤ σ ≤ 1`. Outside that range we use `D₁₇₅₀₀,H`. Both networks share the same frozen adapter weights and the same positions for the eyes, nose and mouth. The interval adds six evaluations of the earlier denoiser to the 35 evaluations of the main one. Karras et al. use the same condition in both denoisers, and show shorter training time as one way to build the comparison model. The low-noise interval is our test of drawing detail at an already chosen pose. The guidance-interval paper reports a separate experiment with classifier-free guidance and finds its main gains at intermediate noise. [Autoguidance](https://arxiv.org/html/2406.02507v3#S4) · [Guidance intervals](https://arxiv.org/html/2404.07724v2#S3)

![Eight identical pose and noise inputs with and without late same-pose autoguidance](figures/diffusion-17500-pose-autoguidance.png)

The changes were small across all 64 matched draws. The median absolute RGB difference was **0.51** levels. Median landmark error was **2.55 px** for the adapter and **2.57 px** with autoguidance. Both turned in the requested direction on all 11 confidently detected turned guides. Two of 56 jointly eligible pairs fell below the large iris-gap threshold, and squared Inception MMD moved from 0.0074 to 0.0077. The angled mouth in column 4 and the broken cheek contour in column 3 remain visible. We kept the original adapter as the controlled-pose reference.

### Push harder and start earlier

Increase the autoguidance weight to 3, so the correction is twice the difference between the late and early denoisers. In a 16-input pilot, the median RGB change from the adapter was **1.99** levels with `0.06 ≤ σ ≤ 1`. Extending the same weight to `0.06 ≤ σ ≤ 4` increased it to **5.19**. Look at the eyes in columns 3 and 5. The wider interval can deepen their colours and outlines while leaving the original geometry. Both reviews used the same portraits.

![Eight exploratory same-pose draws with the adapter and two stronger guidance intervals](figures/diffusion-17500-pose-pilot.png)

## Reproduce the run

Build the native split with [notebook 01](../../notebooks/01_eda_and_preprocessing.ipynb), then fetch the pinned landmarks described in the [training study](../64px-training-study.md#give-facial-structure-its-own-reference). The training script aligns those annotations to the archive hashes and applies the same screened split as the anatomy pilot.

```sh
python -m scripts.train_anime_diffusion --out outputs/resolution64/study/diffusion-seed31 --steps 40000
python -m scripts.evaluate_anime_diffusion outputs/resolution64/study/diffusion-seed31/ema-007500.pt \
  --out outputs/resolution64/study/diffusion-7500-eval --sampler-steps 18 --blind
python -m scripts.compare_anime_diffusion_samplers outputs/resolution64/study/diffusion-seed31/ema-010000.pt \
  --out outputs/resolution64/study/diffusion-10k-solver --device cpu --count 24
```

For the noise-resampling comparison, generate both sets from `$ema_15000` using seed `178031`, 64 portraits and 18 Heun steps. Add the churn flags only to the second run.

```sh
python -m scripts.sample_anime_diffusion "$ema_15000" --out "$heun_draws" \
  --seed 178031 --count 64 --steps 18 --device cpu
python -m scripts.sample_anime_diffusion "$ema_15000" --out "$churn_draws" \
  --seed 178031 --count 64 --steps 18 --device cpu --churn 3 --churn-interval 0.1 4 --churn-seed 178033
python -m scripts.compare_anime_diffusion_checkpoints "$heun_draws/portraits.npz" "$churn_draws/portraits.npz" \
  --out "$churn_review" --seed 178032 --pair-offset 32 --compare-churn --features \
  --exclude-reference data/6282.png --exclude-reference data/1394.png \
  --exclude-reference data/5384.png --exclude-reference data/6662.png
```

For the refinement, use the 128-draw `portraits.npz` and the source-screen key produced by the repair replication above. Substitute `--sigma 0.25` and a separate output directory for the lower-noise run.

```sh
python -m scripts.refine_anime_portraits "$ema_10k" "$repaired_portraits" \
  --previous-key "$source_review_key" --seed 41843 --sigma 0.55 --out "$refinement_out"
```

For the first selection screen, pass the two `portraits.npz` archives from the 96- and 128-draw repair runs in that order.

```sh
python -m scripts.select_anime_diffusion_portraits "$repair_96" "$repair_128" \
  --seed 70319 --out "$selection_out"
```

For the fresh source screen, generate 256 independent inputs from the 10k EMA, repair each portrait, and apply the same ranking rule. `heatmap_unet` points to the frozen eye and mouth repair weights described in [chapter 6](06-repairing-generated-portraits.md).

```sh
python -m scripts.sample_anime_diffusion "$ema_10k" --seed 70321 --count 256 \
  --device cpu --out "$fresh_draws"
python -m scripts.repair_anime_eyes --portraits "$fresh_draws/portraits.npz" --unet "$heatmap_unet" \
  --passes left_eye,right_eye,mouth --match-colour --count 256 --latent-seed 70322 --out "$fresh_repair"
python -m scripts.select_anime_diffusion_portraits "$fresh_repair/portraits.npz" \
  --seed 70323 --out "$fresh_selection"
```

The two local training pilots use the generated outputs above with the screened real training split.

```sh
python -m scripts.train_anime_context_repair --initial-unet "$heatmap_unet" \
  --portraits "$fresh_repair/portraits.npz" --selection "$fresh_selection" --out "$context_out"
python -m scripts.train_anime_layout_diffusion "$ema_10k" \
  --scaffolds "$fresh_draws/portraits.npz" --out "$layout_out"
```

For the checkpoint comparison, run the sampler twice with seed `127031`, count `64`, 18 solver steps and separate output directories at 10,000 and 12,500 updates. Then run the visual and landmark checks on those files.

```sh
python -m scripts.compare_anime_diffusion_checkpoints "$draws_10k/portraits.npz" \
  "$draws_12500/portraits.npz" --out "$checkpoint_review"
```

For the 15,000-update comparison, draw 64 portraits from each of the 12,500 and 15,000 EMAs with seed `153071` and the same 18-step sampler. Use reference seed `153072` and the recorded crop exclusion.

```sh
python -m scripts.compare_anime_diffusion_checkpoints "$fresh_12500/portraits.npz" \
  "$fresh_15000/portraits.npz" --seed 153072 --exclude-reference data/6662.png \
  --features --out "$review_15000"
```

For the interval pilot, use the same `--seed 94862 --count 24 --device cpu` in all three draws from the 12,500-update EMA. Omit the guide for the raw condition. Omit `--guidance-interval` for the full-range condition.

```sh
python -m scripts.sample_anime_diffusion "$ema_12500" \
  --seed 94862 --count 24 --device cpu --out "$interval_draws" \
  --guide "$ema_10k" --guidance 1.5 --guidance-interval 0.2 4
```

For the landmark-weighted pilot, use `--face-weight 0` and a separate output directory for the matched uniform continuation.

```sh
OMP_NUM_THREADS=4 python -m scripts.train_anime_diffusion --from-ema "$ema_12500" \
  --steps 640 --interval 640 --batch 8 --lr 8e-5 --warmup 50 --seed 21507 \
  --ema-halflife-kimg 1.2 --ema-rampup 0.2 --device cpu --precision fp32 \
  --face-weight 3 --out "$faceweighted"
python -m scripts.evaluate_anime_faceweight "$ema_12500" \
  "$faceweight_control/ema-000640.pt" "$faceweighted/ema-000640.pt" --out "$faceweight_review"
```

For the extra original EMA row, sample the same first 24 noises using `--seed 21509 --count 24 --steps 18 --device cpu`. The paired error chart uses bootstrap seed `21511`.

For the eye-pair screen, use the raw 10,000-update draws from seed `70321` above and draw 256 more portraits from the 12,500-update EMA using seed `26523`. Use the same selection seed on each proposal pool and write into separate directories.

```sh
python -m scripts.select_anime_diffusion_portraits "$fresh_raw_draws/portraits.npz" \
  --array images --anatomy --seed 26524 --out "$eye_screen_review"
```

For the 15,000-update replication, draw 256 portraits with seed `162147` and rank with seed `162148`. Pass `--reviewed-exclusions docs/research-results/resolution64/study/portrait-crop-audit/exclusions.csv` when ranking to reproduce the screened reference banks.

The 17,500-update comparison reuses the deterministic 15,000-update samples from seed `178031`. Draw the later checkpoint with the same seed, count and solver steps. Use the comparison command above with seed `178032`, omitting the churn flag and the pair offset.

For the 20,000-update comparison, use seed `208031`, 64 portraits and 18 CPU solver steps for both checkpoints. Compare with seed `208032`, `--features` and the same four exclusions. The screened continuation uses `--from-ema "$ema_20000" --steps 2400 --interval 600 --batch 32 --lr 0.0001 --warmup 200 --seed 29409 --ema-halflife-kimg 20 --ema-rampup 0.1 --device mps --precision bf16`, with `--reviewed-exclusions docs/research-results/resolution64/study/portrait-crop-audit/exclusions.csv`.

For the first screened checkpoint, draw the original `ema-020000.pt` and `ema-000600.pt` from the screened continuation with seed `206031`, 64 portraits and 18 CPU solver steps. Compare with seed `206032`, `--compare-continuation --features` and the four validation exclusions. For the ranking pilot, pass the original EMA draws from seeds `208031` and `206031` to `scripts.select_anime_diffusion_portraits`, with `--seed 208061 --array images --anatomy` and the reviewed exclusions ledger. Shuffle the changed quartets for visual review with seed `208062`.

For the second screened checkpoint, use `ema-001200.pt` with the same sampling seed, count, solver and comparison settings. Its mixed-source grid draws the 32 continuation portraits from a different portion of the sample array than the paired review.

For the final screened checkpoint, draw the original and `ema-002400.pt` with seed `226031`, 64 portraits and 18 CPU solver steps. Use `--compare-continuation --features` and reference seed `226032` with the four original validation exclusions. The archived reference list contains no match for the later photograph exclusion.

For the 22,500-update comparison, draw `ema-020000.pt` and `ema-022500.pt` with 64 inputs from seed `225031` and 18 CPU solver steps. Compare with seed `225032`, `--features --source-both --source-disjoint`, and the four crop exclusions plus `data/10736.png`.

For the 25,000-update comparison, draw `ema-022500.pt` and `ema-025000.pt` with 64 inputs from seed `250031` and the same 18 CPU solver steps. Compare with seed `250032` and the same settings and validation exclusions.
Repeat with MPS sampling, seed `253031` and comparison seed `253032` for the independent replication.

For the 25,000-update ranking, draw 256 images on MPS with 18 steps and seed `255031`. Run `scripts.select_anime_diffusion_portraits` with `--array images --anatomy --seed 255032`. Pass a combined CSV with the [reviewed crop exclusions](../research-results/resolution64/study/portrait-crop-audit/exclusions.csv) and the [validation photograph](../research-results/resolution64/study/portrait-crop-audit/non-anime-validation.csv), preserving the `archive_path` column. Use seed `255033` to sample 24 quartets uniformly without replacement and shuffle which side shows the final selected portrait.

For attention guidance, draw 64 images at 25,000 updates with 18 MPS solver steps from seed `259031`. Repeat with `--perturb-attention bottleneck --guidance 2 --guidance-interval .25 8` and with `--perturb-attention decoder --guidance 1.25 --guidance-interval .25 8`. The CLI weight is `1 + s`. Compare each guided draw to the ordinary one with seed `259032`, `--compare-perturbed-attention --features --source-both --source-disjoint` and the same five validation exclusions.
For the decoder replication, use draw seed `261031` and comparison seed `261032`. The fallback takes its two versions from that same replication.

For adversarial denoising, start both runs from `ema-025000.pt` with `--steps 512 --batch 12 --lr 1e-4 --warmup 40 --ema-halflife-kimg 5 --ema-rampup .15 --interval 256 --seed 263041 --device mps --precision bf16`. Use the combined crop ledger from the ranking experiment and set `--adversarial-weight .25` on the intervention. Draw 64 samples per arm with seed `263042` and the ordinary 18-step solver. Run the comparison with `--compare-adversarial-loss --features --source-both --source-disjoint`, seed `263043` and the same five validation exclusions. The critic probe uses `latest.pt` from the adversarial arm, the control EMA, both sample sets and the comparison's `reference-indices.csv`.

For the weight comparison, train a third continuation with `--adversarial-weight .05` and the same [crop ledger](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/training-exclusions.csv). Draw all three settings with seed `269031` and compare the uniform and low-weight arms using seed `269032`. Run `scripts.compare_anime_spectra` against each weight with the same reference ledger and bootstrap seed `269035`.
For the 96-crop reconstruction test, supply the parent, control and adversarial EMAs to `scripts.evaluate_anime_contours` with `--adversarial --seed 263044`.

For the larger checkpoint gap in autoguidance, reuse the ordinary 20,000-update draws from seed `206031`. Sample the same EMA with `--guide "$ema_2500" --guidance 1.5 --guidance-interval 0.5 4`. Run the comparison with seed `206032`, `--compare-autoguidance --features` and the same four exclusions. The higher-weight pilot uses `--guidance 2 --count 16`.

For the early-guide replication, use noise seed `252071` and comparison seed `252072`. Add `--source-both --source-disjoint --exclude-reference data/10736.png` to the original four exclusions. The pair review uses the first 24 inputs. The two source groups use the remaining 40 inputs, 20 per sampler.

For the 20,000-update churn comparison, use the same ordinary draws. Add `--churn 3 --churn-interval 0.1 4 --churn-seed 206035` on the second draw at seed `206031`. Compare with `--compare-churn --features`, seed `206032` and the same exclusions.

For the conditional face-geometry pilot, the verified crop exclusion applies to the validation draw.

```sh
python -m scripts.train_anime_landmark_diffusion "$ema_15000" --out "$landmark_run" \
  --steps 640 --batch 8 --seed 46231 --device cpu --amplify-guides \
  --exclude-reference data/6282.png --exclude-reference data/1394.png \
  --exclude-reference data/5384.png --exclude-reference data/6662.png

python -m scripts.train_anime_landmark_diffusion "$ema_15000" --out "$early_guidance_run" \
  --replay-conditional "$landmark_run/landmark-denoiser.pt" --seed 46231 --device cpu \
  --amplify-guides --guidance-interval 4 80 \
  --exclude-reference data/6282.png --exclude-reference data/1394.png \
  --exclude-reference data/5384.png --exclude-reference data/6662.png

python -m scripts.train_anime_landmark_diffusion "$ema_15000" --out "$adapter_run" \
  --steps 2400 --batch 8 --seed 46231 --device cpu --multiscale-adapter \
  --reviewed-exclusions docs/research-results/resolution64/study/portrait-crop-audit/exclusions.csv

python -m scripts.train_anime_landmark_diffusion "$ema_15000" --out "$stem_matched" \
  --replay-conditional "$landmark_run/landmark-denoiser.pt" --seed 46231 --device cpu \
  --reviewed-exclusions docs/research-results/resolution64/study/portrait-crop-audit/exclusions.csv
```

Draw the fresh adapter comparison from `$ema_15000` and `$adapter_run/landmark-denoiser.pt` with seed `179051`, 64 portraits and the same 18 solver steps. Pass `--training-guides-seed 179052` only for the adapter. Run the comparison with seed `179053`, `--compare-landmark-adapter --features` and the four validation exclusions above. To rank four candidates per guide, sample 256 portraits with `--draws-per-guide 4`, then pass `--group-by-guide` to the selection script.

For the guide-release comparison, reuse the same adapter samples and generate a second set with `--landmark-min-sigma 0.6`. In the comparison command use `--compare-landmark-interval --features --pair-offset 32` and the same reference seed and exclusions.

For the adapter transfer, use the same adapter, 64 noise inputs from seed `179051` and training guides from seed `179052`. On the second sample call pass `--adapter-base "$ema_17500"`. Compare both sets with seed `179053`, `--features` and the same validation exclusions. For the four-candidate experiment use noise seed `179060`, guide seed `179061`, 256 portraits and `--draws-per-guide 4`. Run the selection script with `--array images --anatomy --group-by-guide --seed 179062` and the reviewed exclusion ledger.

For the fresh 17,500-update comparison, use seed `181031` for both draws and guide seed `181032` for the transported adapter. Compare with seed `181033`, `--compare-landmark-adapter --features --source-both --pair-offset 32` and the same validation exclusions.

For the 20,000-update adapter transfer, reuse the unconditional samples with seed `208031`. Draw the guided set with `--adapter-base "$ema_20000" --training-guides-seed 208033`. Use comparison seed `208034`, `--compare-landmark-adapter --features --source-both` and the same exclusions.

For the refit, use `scripts.train_anime_landmark_diffusion` with the 27,500-update base and the original four-scale checkpoint as `--from-adapter`. Pass `--multiscale-adapter --steps 640 --batch 8 --seed 278041 --device mps` and the portrait crop audit CSV. Draw the transported and refitted settings using `--count 64 --seed 276031 --training-guides-seed 278042 --steps 18 --device mps`. Compare with `--seed 278043 --compare-landmark-refresh --features --source-both --source-disjoint` and the five validation exclusions from the checkpoint review.

For the sampled pose prior, run `scripts.fit_anime_pose_prior --seed 314043 --align-eyes --local-jitter .4` and use the [same crop audit](../research-results/resolution64/study/portrait-crop-audit/exclusions.csv) as the refitted adapter. The two mean-based audits omit `--local-jitter` and use crop and eye-aligned coordinates respectively. Transport the refitted adapter to the 30,000-update EMA and draw 64 ordinary, empirical-guided and prior-guided images with noise seed `314041`, guide seed `314042` where applicable, and 18 Heun steps. For the third arm supply the fitted NPZ through `--pose-prior`. Compare each guided set with the ordinary one at seed `314044` using `--compare-landmark-adapter --lowpass-layout --features --source-both --source-disjoint` and the [reference exclusions](../research-results/resolution64/study/diffusion-30000-pose-prior/local/excluded-references.csv). The triplet and source shuffles use seeds `314045` and `314046`.

For the early release, use the refitted checkpoint with the same noise and pose seeds and add `--landmark-min-sigma 2`. Use `--compare-landmark-interval` with the same validation draw.

For the masked redraw, draw 32 ordinary portraits from the 20,000-update EMA with seed `221061`. Run `python -m scripts.evaluate_anime_masked_edm "$ema_20000" "$masked_draw/portraits.npz" --out "$masked_run" --seed 221062 --strength 0.9 --reviewed-exclusions docs/research-results/resolution64/study/portrait-crop-audit/exclusions.csv`.

For the one-eye jump study, draw 128 ordinary portraits from the 30,000-update EMA with `--seed 307031 --steps 18 --device mps`. Pass the archive and the same checkpoint to `scripts.study_anime_eye_redraw` with `--seed 307032 --count 48 --strength 1.6 --device mps`, the [reviewed marks](../research-results/resolution64/study/diffusion-30000-local-eye-redraw/marks.csv) and the [combined crop ledger](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/training-exclusions.csv).

For the thin-line repair, pass the 27,500-update EMA and its ordinary draw with seed `276031` to `scripts.study_anime_line_repair`. Use `--steps 240 --seed 281041 --device mps`, the portrait crop audit as `--reviewed-exclusions` and the [six-pixel ledger](../research-results/resolution64/study/diffusion-27500-line-repair/marks-276031.csv) as `--marks`. Repeat with seed `281051`. Each paired interval resamples the 64 per-portrait error differences 10,000 times with seed `281044`.

Repeat with `--strength 1.6` and a separate output path. For the learned adaptor, train with `python -m scripts.train_anime_masked_adapter "$ema_20000" --out "$masked_adapter" --seed 221071 --steps 800 --interval 400 --batch 8 --reviewed-exclusions docs/research-results/resolution64/study/portrait-crop-audit/exclusions.csv`. To evaluate its first checkpoint add `--masked-adapter "$masked_adapter/adapter-000400.pt"` to the 0.9 redraw command with another output path.

For the two final-adaptor comparisons replace the adaptor path with `adapter-000800.pt`. For the noise-only condition add `--discard-editable --strength 3`. Keep seed `221062` across these comparisons.

For the decoder attention experiment, run the contour-control command below with the 20,000-update EMA, `--seed 225011`, reviewed exclusions and contour weight `0`. Repeat with `--attention32` and a separate directory. Draw both continuations with seed `225012` and compare with `--compare-attention32 --features`, seed `225013` and the same validation exclusions.

For the landmark-strength comparison, reuse the trained adapter, later base, noise seed and guide seed from the fresh 17,500-update comparison. Add `--landmark-strength 0.65` to the second draw. Compare the guided sets with seed `181033`, `--compare-landmark-strength --features` and the same validation exclusions.

For the paired-eye study, draw 256 ordinary portraits from the 27,500-update EMA with `--seed 294031 --steps 18 --device mps`. Pass the archive to `scripts.study_anime_eye_pairs` with seed `294032`, 500 updates and the [combined crop ledger](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/training-exclusions.csv).

For the contour experiment, repeat this command with weight `0` and a separate output directory.

For the Haar continuation, start both runs with `--from-ema "$ema_30000" --steps 512 --interval 256 --batch 12 --lr 1e-4 --warmup 40 --ema-halflife-kimg 5 --ema-rampup .15 --seed 310041 --device mps --precision bf16` and the [combined crop ledger](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/training-exclusions.csv). Add `--wavelet-weight 2` to the intervention. Draw 64 portraits per final EMA with seed `310042` and 18 Heun steps. Use `--compare-wavelet-loss --lowpass-layout --features --source-both --source-disjoint` with comparison seed `310043` and the [five reference exclusions](../research-results/resolution64/study/diffusion-30000-review/excluded-references.csv). For reconstruction use `scripts.evaluate_anime_contours --wavelet --seed 310044 --device cpu` with the parent and both continuation checkpoints. For the high-band measurement use `scripts.compare_anime_spectra` with the comparison's reference ledger and seed `310045`.

For feature matching, start both arms from the 27,500-update EMA. Use 512 updates at batch 12, seed `285041`, BF16 on MPS, learning rate `1e-4`, warmup 40, EMA half-life 5 kimg, ramp-up 0.15, checkpoint interval 256 and the combined crop ledger from the critic-weight experiment. Set `--perceptual-weight 8 --perceptual-teacher "$ema_27500"` on the intervention. Draw from both final EMAs with seed `285042`, 64 samples and 18 Heun steps. Use `--compare-perceptual-loss --features --source-both --source-disjoint` with seed `285044` and the five recorded validation exclusions. Run `scripts.evaluate_anime_contours --perceptual` with seed `285043` for the held-out reconstruction measurements.

For the same-stroke probe, pass `"$ema_27500"` to `scripts.probe_anime_perceptual` with the same crop ledger as `--reviewed-exclusions` and seed `285045`.

```sh
OMP_NUM_THREADS=4 python -m scripts.train_anime_diffusion --from-ema "$ema_17500" \
  --out "$contour_run" --steps 640 --interval 640 --batch 8 --lr 8e-5 --warmup 50 \
  --seed 27319 --ema-halflife-kimg 1.2 --ema-rampup 0.2 --device cpu --precision fp32 \
  --reviewed-exclusions docs/research-results/resolution64/study/portrait-crop-audit/exclusions.csv \
  --contour-weight 0.5
python -m scripts.evaluate_anime_contours "$ema_17500" "$uniform_run/ema-000640.pt" \
  "$contour_run/ema-000640.pt" --out "$contour_reconstruction" --seed 27320
```

Sample each continuation with `--seed 27321 --count 64 --steps 18 --device cpu`. Compare both sets with seed `27322`, `--compare-contour-loss --features` and the validation exclusions from the checkpoint comparisons.

For same-pose autoguidance, use the full-strength adapter draw on the later base from seed `181031` as the control. Draw again with `--guide "$ema_15000" --guide-with-landmarks --guidance 1.5 --guidance-interval 0.06 1`. Compare the two archives with seed `181033`, `--compare-landmark-autoguidance --features` and the same validation exclusions.

For the wider-interval pilot, draw 16 portraits in each of the three arms. Keep seed `181031`, guide seed `181032` and the same adapter and base. Leave autoguidance disabled for the control. Use `--guide "$ema_15000" --guide-with-landmarks --guidance 3` for both guided arms, with ranges `0.06 1` and `0.06 4`. The sampled guide subset depends on the requested count, so generate a 16-draw control for this pilot.

For the flip comparison, sample the 25,000-update EMA twice with `--count 64 --seed 272041 --steps 18 --device mps`. Add `--flip-average` to the second draw. Use `--seed 272042 --compare-flip-average --features --source-both --source-disjoint` when comparing the two archives, with the five paths in the flip review's exclusion CSV. For the replication use count `128`, sample seed `273041` and comparison seed `273042`.

For the ordinary checkpoint comparison, sample the 22,500, 25,000, 27,500 and 30,000-update EMAs with `--count 64 --seed 276031 --steps 18 --device mps`. Use `--seed 276032 --features --source-both --source-disjoint` for the same reference draw with the [five recorded exclusions](../research-results/resolution64/study/diffusion-30000-review/excluded-references.csv).

For Smoothed Energy Guidance, use the 30,000-update EMA and the same sampling settings. Add `--smooth-attention decoder --query-blur 1 --guidance 2 --guidance-interval .25 8`, then run again with `--query-blur inf` and a different output directory. Compare each draw with ordinary Heun using `--compare-smoothed-attention` and the same reference settings. Use the comparison's reference ledger with `scripts.compare_anime_spectra` and seed `302033`. The visual triplets use sample indices 24 through 47, shuffled with seed `302034` in ordinary, one-token, spatial-mean order.

For the weight-blend experiment, pass the three EMA files in increasing order to `scripts.blend_anime_diffusion_checkpoints --weights 1 2 4`. Pass the full 27,500-update training checkpoint and `--live-weight .25` for the second mix. Draw from both mixes and the original 27,500 EMA with count 64, seed `289031`, 18 Heun steps and MPS. Compare each mix with the original using `--compare-ema-blend --features --source-both --source-disjoint`, seed `289032` and the same validation exclusions. Shuffle each of the first 24 triplets with seed `289033` and group order original, snapshot blend, live-weight mix.

Add `--resume` with the existing run directory to continue from `latest.pt`. The current script saves both the batch-sampling and dropout random states. A two-update CPU check matched model and EMA tensors exactly between a continuous run and a checkpoint resume. Early checkpoints from the initial script lack the dropout state.

To stage the Python files for a GPU runtime, run `python scripts/make_colab_bundle.py --source-only`. A T4 uses CUDA FP16 with gradient scaling when `--precision auto` is selected. The measured experiment above used Apple MPS. [Google Colab in VS Code](https://developers.googleblog.com/en/google-colab-is-coming-to-vs-code/)
