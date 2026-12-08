# Making 64 px anime faces more convincing

**Project 28 · Research notes**

The [training study](64px-training-study.md) follows both training seeds from the first 64 px baseline through matched continuations, blind portrait reviews and discriminator checks.

For the later experiments, start with the [portraits that fooled the discriminator](64px-training-study.md#check-the-deeper-head-on-two-seeds), then follow the separate tests for [edge sharpness](64px-training-study.md#can-the-discriminator-tell-which-lines-are-sharper) and [facial geometry](64px-training-study.md#change-the-geometry-at-a-fixed-latent). The grids let you compare what the scores see with what changes in the drawing.

For a direct answer about the discriminator, see the [same portrait with different neighbours](64px-training-study.md#can-the-neighbours-change-the-verdict). For a comparison of the drawing itself, see the [blind contour review](64px-training-study.md#can-the-outlines-carry-the-drawing).

The selected checkpoint comes from the seed-29 run at 36,000 updates. It drew 5 clear faces, 16 uncertain faces and 3 with major defects in a fresh blind screen of 24. The two 40k finalists had more major defects. The strongest earlier panel overestimated how often the output looked clear.

The later study compares that GAN with a compact diffusion denoiser and applies the trained landmark-guided repair to both families. [Diffusion, autoguidance and the blind panels](theory/07-diffusion-models.md)

The compact models learned the anime split from random weights. The [transfer study](theory/08-face-generators-and-transfer.md#which-weights-came-from-somewhere-else) compares them with public anime checkpoints and adapts a native 64 px human-face denoiser. A [published GAN study](theory/08-face-generators-and-transfer.md#transfer-how-the-pose-changes) shows a different way to carry pose variation across domains, by matching how source and target features respond to the same latent change.

The ordinary diffusion model learns to denoise and uses no discriminator. In a trial that added a discriminator, it accepted all **64 critic-trained samples** and **45 of 64** held-out drawings. The trained critic reacted much more strongly to a softened edge than to reduced colour contrast at the same RGB distortion. This trial explains why the later experiments check faces directly as well as analysing the training loss. [Matched portraits and discriminator measurements](theory/07-diffusion-models.md#sharper-reconstruction-and-rougher-linework)

### Look at both eyes

A discriminator can recognise eye-like texture while missing that two open eyes disagree in size. Try the second column below. Widening one eye changes the expression and the geometry without affecting the nose, mouth or hair. The top row contains the original validation drawings. Each row below changes the same drawings.

![Original and individually edited anime eyes](research-figures/eye-critic-edits.png)

Our whole-image discriminator, local PatchGAN-like head and spatial layout head reacted differently to 192 such examples. Widening one eye lowered the mean patch score by a median of 0.007 across the examples. Editing both eyes lowered that score further. A local score can respond to texture while missing how two facial regions fit together. A critic that compares both eyes directly can account for pose and visibility. [Controlled comparison and formula](64px-training-study.md#does-the-judge-compare-the-two-eyes) · [Original pix2pix patch-size examples](https://phillipi.github.io/pix2pix/images/index_facades2_patchsize_variations.html)

### Balance a face at its own angle

A turned head can have unequal visible cheeks and eyes. The geometry pilot aligns the eye-corner centres, accounts for the nose's sideways offset and checks the jaw, brows, nose and mouth against drawings at a similar estimated pose. It leaves the opening of the eyelids outside the loss. The guided pilot reduced severe defects in one small review, while feature coverage fell from 0.381 to 0.236. This borrows the idea from the earlier colourisation experiments that the representation matters as much as the choice of loss. [Whole-face pilot and dataset screening](64px-training-study.md#whole-face-balance-at-different-angles)

## Start with the blur

Look at the bottom row. The 64 px model draws sharper fringes and more visible irises. It also draws broken eyelid lines and a few patches of noisy colour. Now that the generator has enough pixels to draw those details, the next question is **whether it puts the details in the right places**.

![Eight matched latent inputs for the 32 px baseline, the 32 px perceptual model, and the native 64 px baseline](research-figures/resolution-comparison.png)

*Project result. Each column starts from the same latent input. The networks learned different mappings, so faces can differ across rows. The 32 px images are displayed at 64 px using bicubic resizing. [Scores from the resolution experiment](research-results/resolution64/metrics.csv)*

The working baseline uses the original 64 × 64 Anime Faces images, with 13,647 train, 1,697 validation and 1,685 test examples. It was trained for 10,000 updates with batch size 32 and seed 28. The dataset and split stay fixed in the experiments below. Here, a convincing face has coherent features and linework for its anime style. An eye hidden by hair or a stylised asymmetry can be intentional. Anime-specific GAN work shows why it is useful to study this domain directly. [Dataset](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1) · [Jin et al., *Towards the Automatic Anime Characters Creation with Generative Adversarial Networks*](https://arxiv.org/abs/1708.05509)

## Have I seen this face before?

Pick the two short black-haired characters in the top row below, columns 3 and 4. Follow the pointed strand between their eyes. Even the small turn of the chin is familiar. The generator drew these portraits from two different random inputs. Their average colour difference is less than five levels on a scale from 0 to 255.

![Four selected pairs of similar generated portraits in each of two models](research-figures/transport-neighbours-40k.png)

We searched for close pairs to make them visible in this figure. How common are they? Across the 512 outputs of the compact control, **816 pairs** passed our similarity threshold. A new training loss asked each generated portrait to find a different real match. The count fell to **634 pairs**. The same check found **six** among 512 real portraits. Narrowing the comparison to characters with similar eye-line angles and eye widths still leaves a large gap.

What did the discriminator think? The one trained alongside the new generator approved **zero of its own 512 portraits** and **307 of the other generator's 512 portraits**. One character can look familiar to a reader while a discriminator finds a small detail that gives its source away. That is why we look at random drawings, repeated pairs and the critic's answers side by side. [The matching example](64px-training-study.md#what-if-every-face-needs-a-different-match) · [The pose check](64px-training-study.md#can-a-familiar-pose-explain-the-repeated-faces) · [The larger model](64px-training-study.md#a-larger-generator-at-the-same-resolution)

## Can it draw this character again?

Look at the stern blond character on the far right of the first row. Underneath is the generator’s attempt to draw that person from a code supplied by an encoder. It finds light hair, but the expression becomes a small smile with rounded eyes. It does something similar to several very different people in the same row.

![Real targets, two reconstructions per target, and eight new characters from random codes](research-figures/posterior-38k-reconstructions.png)

A lower reconstruction error tells us the code carried something useful. To find out whether the generator can invent a convincing character, look at the bottom row, where it starts with fresh random numbers. Then try picking the better face in each of the eight blind pairs in the training study. [Try the blind pairs](64px-training-study.md#what-did-the-encoder-learn)

There is another way to get a cleaner portrait at the same resolution. Draw four candidates and keep the one that falls closest to familiar training examples relative to their local spacing. In a small shuffled panel this removed the six major defects seen among 24 ordinary draws. It also made certain faces appear more often. Look at the adjacent pink-haired portraits in the selected row. [See the four-draw experiment and its cost](64px-training-study.md#what-happens-when-we-keep-one-of-four-drawings)

## One check we have already run

At sampling time, ψ tells us how much of a style vector's distance from its average to keep. Start from a style coordinate of 6 with an average of 2. At ψ = 0.75, the new coordinate is 2 + 0.75 × (6 − 2) = 5. The model weights stay fixed. [Karras, Laine and Aila, *A Style-Based Generator Architecture for Generative Adversarial Networks*, Appendix B](https://arxiv.org/html/1812.04948#A2)

![Three rows of native 64 px anime faces with psi set to 0.50, 0.75, and 1.00](research-figures/truncation-validation.png)

*Project result. Follow one column down to see how ψ changes one latent. Across the rows, notice how similar the head poses and colour palettes appear.*

| ψ | MMD² to real validation | Mean pair cosine distance |
| ---: | ---: | ---: |
| 0.50 | 0.10534 | 0.24393 |
| 0.75 | 0.10395 | 0.25117 |
| 1.00 | 0.10624 | 0.26729 |
| Real validation reference | | 0.27664 |

We used the saved 64 px checkpoint, 512 real validation images and the same 512 latent vectors per setting. The reference draw used NumPy seed 173. Latent sampling used seed 1028 and the style centre used 2,048 mapped vectors from seed 828. MMD² averages eight blocks of 64 real and 64 generated examples in frozen Inception-v3 features. The pair statistic averages 256 disjoint cosine distances. [Validation scores](research-results/resolution64/research/truncation-validation.csv) · [Scores by block](research-results/resolution64/research/truncation-blocks.csv)

At ψ = 0.75, MMD² was lower than at ψ = 1 in six of the eight blocks. The gap in the mean was 0.00229, while pair distance fell by 0.01612 and moved further from the real validation value. This makes ψ = 1 a sensible primary setting for comparing training changes. We can report ψ = 0.75 as a secondary view. These measurements come from one checkpoint. The eight blocks reflect variation among evaluation samples from that checkpoint.

## Let the control run longer

The original GAN theorem answers a question about the ideal objective. For a fixed generator and an optimal discriminator, Goodfellow et al. show in **Theorem 1** that the minimax criterion has its global minimum when the generated and real distributions agree. Its value is then −log 4. This is the result for the population objective under the paper's assumptions. Our finite networks alternate Adam updates and use the non-saturating generator loss. The theorem gives us a target for the game and leaves open what will happen after another 4,000 updates. [Goodfellow et al., *Generative Adversarial Nets*, §4](https://arxiv.org/html/1406.2661#S4)

**Experiment.** Replay seed 28 and save the live generator, discriminator, EMA generator, both optimizer states and the random streams. Record the same grids and validation scores at 8,000, 10,000, 12,000 and 14,000 updates. We currently have EMA generator checkpoints. Replaying the run gives us the full state needed for a matched fork. If the unchanged control continues to improve, a new method needs to beat that longer control at the same update count.

## R1 and the discriminator

Think about a tiny change to the grey border of an eyelid. If that small input change makes the discriminator's score jump, the gradient it gives the generator can be sharp around that part of a real face. R1 adds a cost for such sensitivity around real training images.

```text
R1 = (γ / 2) × average over real images of ‖gradient of D(x) with respect to x‖²
D loss = original logistic discriminator loss + R1
```

For example, suppose a two-coordinate input gradient is (0.3, 0.4). Its squared length is 0.25. With γ = 1, that example contributes 0.125 before batch averaging. On a 64 px RGB image, the norm runs over all 12,288 input values. The input scale matters, so keep the existing [−1, 1] normalisation when comparing γ.

**Theorem 4.1** in Mescheder et al. proves local convergence for their regularised simultaneous and alternating gradient methods under stated assumptions, for small enough learning rates and initialisation near an equilibrium. The local linear rate concerns the training dynamics in that neighbourhood. Applying the regulariser to our Adam run is an empirical test of whether it steadies training and improves the drawings. [Mescheder, Geiger and Nowozin, *Which Training Methods for GANs do actually Converge?*, §4.2](https://arxiv.org/html/1801.04406#S4.SS2)

**Experiment.** First time a batch of 32. Then compare γ = 0 and an exploratory γ = 1 with the penalty added on each discriminator update. Keep the logistic loss, learning rates and EMA schedule fixed. The implementation probe already passed on MPS for two synthetic 64 × 64 RGB inputs. It differentiated the penalty back to the discriminator weights and checked the resulting gradients were finite. That probe exercises the extra derivative. The training comparison will tell us about cost and quality. Our discriminator shares a minibatch spread feature, so a gradient of the sum of batch logits can include cross-image effects. Record that definition and keep the spread feature in both arms. [MPS probe](research-results/resolution64/research/r1-smoke-check.json)

A smooth loss trace can accompany worse images, so keep the visual scores and coverage check.

## Augmentation as a second lever

What if the discriminator recognises the training set more readily than it recognises convincing anime faces? Compare its scores on a fixed real training sample and real validation sample, using the same batch size, evaluation setup and no augmentation. If the gap grows over training, inspect the examples and test a small augmentation policy. DiffAugment applies the same distribution of differentiable transforms to real and generated samples during discriminator training. The generator also receives gradients through the transform when it learns. The authors show the two update paths side by side. [Zhao et al., *Differentiable Augmentation for Data-Efficient GAN Training*, official overview](https://hanlab.mit.edu/projects/diffaug#overview)

**A small example of leaking.** Suppose heads face either left or right. A flip with probability p mixes counts in each direction with weights 1 − p and p. If p = 0.5, a set of only left-facing heads and a set of only right-facing heads both look like a 50–50 mixture to the discriminator. With p = 0.25, the two mixtures still differ. StyleGAN2-ADA Appendix C.2 explains the general principle. An invertible operator on distributions preserves their identifiability. That argument assumes the augmented distributions match at the population level. It does not certify a finite training run. Our toy flip probability is distinct from the full ADA pipeline's controller probability. [Karras et al., *Training Generative Adversarial Networks with Limited Data*, Appendix C.2](https://arxiv.org/html/2006.06676#A3.SS2)

**Experiment.** Compare no augmentation with one fixed, mild policy first. Try horizontal flips and small translations with an explicit chance of an untouched image. Apply the same transform distribution on both paths, allow gradients through fake images, and use a separate augmentation RNG so data and latent draws stay paired. Inspect image borders for introduced seams and check that translated crops keep the eyes. Add ADA's adaptive controller as a later comparison if a fixed policy helps and the best strength looks sensitive to training time. Figure 4 shows why there is a separate question about augmentation strength and dataset size. [ADA, Figure 4](https://arxiv.org/html/2006.06676#S2.F4)

## When sharp lines become grid patterns

A pixel grid cannot sample arbitrarily fine patterns. **Shannon's sampling theorem, Theorem 1**, gives exact reconstruction for an ideal bandlimited signal sampled at the specified rate. On a grid with one sample per pixel unit, cosine waves starting at their peak and oscillating at 0.6 and 0.4 cycles per pixel give the same samples. Excess frequency has folded into the representable band. That is aliasing. Anime linework is richer than this toy signal. The toy explains why filtering a resize can change which patterns survive. [Shannon, *Communication in the Presence of Noise*, Theorem 1](https://fab.cba.mit.edu/classes/S62.12/docs/Shannon_noise.pdf)

![Two 32 px Distill examples enlarged side by side, one with the repeating texture from transposed convolution and one from resize-convolution](research-figures/checkerboard-examples.png)

*The left sample has transposed convolutions in the last two layers. The right uses resize-convolution throughout. The images come from the authors' random-weight examples and were enlarged and labelled here. Their left-hand architecture differs from our existing nearest-neighbour resize plus convolution baseline. [Odena, Dumoulin and Olah, *Deconvolution and Checkerboard Artifacts*](https://distill.pub/2016/deconv-checkerboard/) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)*

![StyleGAN3 illustration of ideal signals, discrete samples, and reconstructed signals before and after a pointwise nonlinearity and filtering](research-figures/sampling-nonlinearity.png)

*Look at the centre column. The reconstructed signal on the bottom differs from the ideal signal on top after the nonlinearity. The right column shows the filtered version. Resized still at 2.58 s from video 7 of Tero Karras, Miika Aittala, Samuli Laine, Erik Härkönen, Janne Hellsten, Jaakko Lehtinen and Timo Aila, **Alias-Free Generative Adversarial Networks**. [Author demo](https://nvlabs.github.io/stylegan3/) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)*

![StyleGAN3 translation-equivariance comparison with aligned faces and colour error maps](research-figures/translation-equivariance.png)

*Read each triplet as two aligned face images and an error map. Large coloured errors trace where features moved inconsistently. This is a diagnostic on the authors' models, using their controllable spatial input. Resized still at 1.98 s from video 5 of Tero Karras, Miika Aittala, Samuli Laine, Erik Härkönen, Janne Hellsten, Jaakko Lehtinen and Timo Aila, **Alias-Free Generative Adversarial Networks**. [Author demo](https://nvlabs.github.io/stylegan3/) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)*

**Experiment.** If zoomed crops and averaged spectra show a grid-specific pattern, compare the existing final 32 → 64 resize with a fixed low-pass filter on that one stage. Log spatial spectra and compare close-ups of the same random inputs at native resolution. The filter might remove a repeated pattern and also soften eyelashes. The small ablation tests the final resize. StyleGAN3's full design also addresses other sources of aliasing, including nonlinearities. [Karras et al., *Alias-Free Generative Adversarial Networks*, §§3.1–3.4](https://arxiv.org/html/2106.12423#S3)

## Try weight demodulation if activation spikes repeat

Our generator applies convolution, instance normalisation and an affine style in each block. StyleGAN2 Figure 1 shows that a local activation spike can dominate the spatial statistics used by instance normalisation. Figure 2 shows how the authors instead move scaling into the convolution weights and normalise the resulting weights for each output channel. [Karras et al., *Analyzing and Improving the Image Quality of StyleGAN*, §2](https://arxiv.org/html/1912.04958#S2)

For a toy convolution with styled weights (3, 4), the L2 norm is 5. Demodulation divides the weights by roughly 5, yielding (0.6, 0.8). Its interpretation as a way to control output variance relies on assumptions about the input activations. The practical question is whether this architectural change makes our faces less prone to recurring texture defects.

**Experiment.** Inspect native 64 px activation maps on fixed latents. If sharp spikes recur with visible blobs, train a fresh demodulation arm and a fresh baseline on the same split and update budget. Keep filter, loss and sampling settings fixed. Compare local glitches and report speed and memory. A trained AdaIN layer and a modulated convolution use different parameterisations, so rerunning the baseline is part of the comparison.

## Give quality and variety separate scores

A model could draw a clean face and then draw almost the same face again. Mean pair distance in Inception features can flag a change in spread, but it cannot show whether uncommon poses are covered. Generative **precision** estimates how often generated points fall inside a neighbourhood of real points in feature space. **Recall** reverses the question and estimates how much of the real set lies inside the generated neighbourhoods. These are feature-based estimates and remain sensitive to the encoder, sample size, outliers and the neighbour count.

![Authors' example of face samples and precision and recall curves at different truncation settings](research-figures/precision-recall-truncation.png)

*As ψ grows in this particular experiment, the faces vary more, recall rises and precision falls. The pattern is an example from a different GAN and dataset. Resized from the official repository for **Improved Precision and Recall Metric for Assessing Generative Models** by Tuomas Kynkäänniemi, Tero Karras, Samuli Laine, Jaakko Lehtinen and Timo Aila. [Paper and Figure 2](https://arxiv.org/html/1904.06991#S2) · [Author visual and licence](https://github.com/kynkaat/improved-precision-and-recall-metric#licenses) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)*

**Why MMD² stays in the table.** Gretton et al. prove in **Theorem 5** that if the kernel defines a universal RKHS on a compact space, population MMD is zero exactly when the distributions match. Our cubic kernel does not have that universality property. In one dimension, consider a distribution equally split between −1 and +1. Compare it with one that puts half its mass at 0 and a quarter at each of −√2 and +√2. Both have mean 0, second moment 1 and third moment 0. The fourth moments differ, at 1 and 2 respectively. A cubic kernel can miss this difference. Our measured MMD² still serves as a useful paired comparison in the fixed feature space. It has finite-sample noise and is one part of the evidence. [Gretton et al., *A Kernel Two-Sample Test*, Theorem 5](https://jmlr.org/papers/volume13/gretton12a/gretton12a.pdf#page=5) · [Bińkowski et al., *Demystifying MMD GANs*](https://proceedings.mlr.press/v80/binkowski18a.html)

**Review protocol.** Preselect latent IDs and shuffle the arm labels for visual review. Score clear linework, coherent visible features and unwanted artifacts separately. Keep a fixed random grid for comparison and a separately labelled failure grid for diagnosis. Report generative precision and recall with the same encoder and k, plus MMD² and pair cosine distance. Check suspiciously close training neighbours by aligning the actual image pairs for inspection. Similarity is evidence for review, and copying requires stronger evidence. Use validation to choose settings and preserve the existing test split for a final comparison.

## Keep one research question per run

| Order | Paired comparison | Evidence to collect |
| --- | --- | --- |
| 1 | Baseline at 10,000 vs. 14,000 updates | Determine whether extra time alone improves fixed grids and validation scores |
| 2 | Longer baseline vs. R1, forked from an 8,000-update replay | Look for fewer structural defects and steadier validation without a loss of coverage |
| 3 | Baseline vs. fixed mild augmentation, with R1 held at zero | Check the discriminator train/validation gap, recall and possible leaks |
| 4 | Final-stage filter or fresh weight demodulation, one change at a time | Follow a diagnosed grid pattern or recurring activation spike |
| 5 | Adversarial-only vs. feature mean vs. mean plus spread | Test whether feature matching helps without shrinking coverage |

The last comparison connects back to the 32 px extension. Two per-image channel means of (0.2, 0.8) and (0.5, 0.5) have the same batch mean. Their population standard deviations are 0.3 and 0.0. A spread term distinguishes them. Compute one spatial mean per image and channel, then compare means and standard deviations across images in a frozen encoder. Establish a **mean-only 64 px** arm first, then add the spread term with a logged weight. Matching these two moments leaves spatial arrangement and many other properties unconstrained. [Salimans et al., *Improved Techniques for Training GANs*, §3.1](https://arxiv.org/abs/1606.03498)

Use seed 28 for the first paired screen. Repeat promising comparisons with new paired seeds and report the change for each seed. Match updates, data and latent streams, and report wall time separately. The [training study](64px-training-study.md) reports the later R1, augmentation, demodulation and feature-spread measurements. The new [close-pair experiment](64px-training-study.md#how-close-can-two-portraits-be) measures how often different latent inputs yield similar portraits, and [the reconstruction experiment](64px-training-study.md#can-the-discriminator-redraw-the-layout) asks whether the discriminator's features retain the facial layout.
