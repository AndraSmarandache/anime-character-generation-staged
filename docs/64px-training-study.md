# Does the discriminator believe these faces?

**Project 28 · 64 px training study · seeds 28 and 29**

The first 64 px model makes visible irises and strands of hair. A few faces still have broken lines or distorted features. We want coherent anime portraits across random inputs, including different poses and expressions. We can test whether the discriminator accepts particular drawings, then check whether that agrees with what we see.

![Sixteen consecutive 64 px generated faces, numbered from 01 to 16](research-figures/baseline-visual-review.png)

*Generated examples from the 10,000-update baseline. Nearest-neighbour zoom preserves the native samples. The grid contains only model outputs.*

In the top row, the eye area of **02** blends into the dark fringe. **09** has an interrupted eye contour and an irregular lower outline. **10** and **14** repeat a similar face with an uneven eye line. The fringe on **01**, **08** and **12** makes one eye harder to judge. Occlusion and stylisation are both common in this dataset, so the review treats an ambiguous feature as uncertain. These examples motivated three criteria for later review. Look at the placement of visible features, the continuity of linework, and artefacts that interrupt the drawing.

## What a positive score means

Our discriminator returns a number called a **logit**. With the usual sigmoid conversion, logit 0 corresponds to 0.5. A positive logit puts a sample on the real side of that threshold.

```text
sigmoid(s) = 1 / (1 + exp(−s))
real-side rate = number of logits above zero / number of samples
```

For equal class priors, the optimal discriminator in the original GAN game is a probability ratio. If the two distributions put equal density at a point, this ratio is 0.5. Both logistic loss terms then contribute log 2, giving a total of about 1.386. This value also occurs for a discriminator that always outputs zero logits. We can use individual scores and ranking to tell those situations apart more directly. [Goodfellow et al., *Generative Adversarial Nets*, Proposition 1 and Theorem 1](https://arxiv.org/html/1406.2661#S4)

```text
D*(x) = p_real(x) / (p_real(x) + p_generated(x))
AUC   = P(logit(real) > logit(generated)) + 0.5 × P(tie)
```

AUC checks ordering across pairs. For example, nearly every logit can be positive even if real logits tend to be larger. The threshold-based acceptance rate will then be high and the ranking can still distinguish the two groups. A classifier used as a two-sample test is trained and checked on separated samples. Here we are examining the training discriminator as a diagnostic, and it has already adapted to its own live generator. [López-Paz and Oquab, *Revisiting Classifier Two-Sample Tests*](https://arxiv.org/abs/1610.06545)

## A longer baseline, R1 and augmentation

We replayed the 64 px baseline for 8,000 updates. The three continuations each started from that state with the same live generator, discriminator, EMA weights and two Adam optimiser states. They received the same train sample and latent streams, with an independent stream for augmentation. The three arms each ran for 6,000 more updates.

| Arm | Change |
| --- | --- |
| Baseline | Continue the original logistic objective |
| R1 | Add a real-image gradient penalty on each discriminator update with γ = 1 |
| Augmentation | Enable a flip-and-translation policy with probability 0.25 per image |

If augmentation was enabled for an image, it could be horizontally flipped with probability 0.5 and translated by up to two pixels on each axis using reflected borders. The policy was applied to real and generated images when learning the discriminator, and to generated images on the generator update. R1 computed the input gradient of the batch logit sum. Our batch spread channel can contribute cross-image terms to that gradient. [Mescheder et al., §4](https://arxiv.org/html/1801.04406#S4) · [Zhao et al., *Differentiable Augmentation for Data-Efficient GAN Training*](https://arxiv.org/abs/2006.10738)

![First eight paired latent inputs for the 10k control, 14k control, R1 and augmentation](research-figures/matched-14k.png)

*The first eight of 512 fixed latent inputs at ψ = 1. The baseline's second output has clearer eye geometry after 4,000 further updates. Some of its fifth and sixth outputs still have discontinuities around the eyes. The augmentation row includes several clear irises and a fifth face with unresolved linework around the mouth. This grid is a small view of the samples.*

## What the discriminator accepted

For each saved discriminator, we measured 512 real train images, 512 unseen real validation images and 512 generated images at ψ = 1. Both the training generator and its exponential moving average (**EMA**) generated samples, using the same latent vectors. Real and fake images were scored in separate batches of 32 without evaluation augmentation. Keeping batch composition fixed matters because the discriminator uses a minibatch spread feature.

| Checkpoint | Real validation above 0 | Live fake above 0 | EMA fake above 0 | AUC vs. live | AUC vs. EMA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline 10k | 28.3% | 1.2% | 0.0% | 0.738 | 0.982 |
| Baseline 14k | 58.0% | 2.5% | 0.0% | 0.870 | 0.999 |
| R1 14k | 98.8% | 91.4% | 3.9% | 0.883 | 0.997 |
| Augmentation 14k | 85.0% | 63.9% | 0.0% | 0.759 | 0.999 |

At 14k with R1, **468 out of 512 live fakes** scored above zero. The discriminator still ranked a random validation image ahead of a random live fake about 88% of the time. With EMA outputs the count above zero was **20 out of 512**. These outcomes answer different questions. The live images were frequently accepted at the zero threshold, while the EMA samples that we usually show were rarely accepted. The difference between train and validation real scores is a diagnostic for overfitting. The four logit gaps ranged from about 0.05 to 0.19 in these snapshots, which alone gives insufficient evidence to say the discriminator memorised training images. [Full discriminator table](research-results/resolution64/study/seed28/discriminator.csv) · [Karras et al., ADA, Figure 1](https://arxiv.org/html/2006.06676#S2.F1)

![Bar charts comparing acceptance rates and AUC for live and EMA samples](research-figures/discriminator-acceptance.png)

*On the left, zero is the classification threshold. On the right, the dotted line marks the AUC of random ordering. Read the R1 bars across the two panels to see how frequent acceptance and strong ranking can occur together.*

![Most positively scored live-generated faces from each discriminator, with their logits below each crop](research-figures/live-highest-d.png)

*Selected examples. The R1 discriminator gives some repetitive faces positive logits. In the augmentation row, several high-scoring portraits have harsh colour transitions on the cheeks. The ranking is useful for looking for blind spots. This selected row cannot estimate how often such artefacts occur.*

## Quality and coverage tell a different story

All scores below use the same validation draw (seed 173), 512 generated images per setting (latent seed 1028), and the same frozen Inception-v3 features. Generative precision and recall use Euclidean distances to the third nearest point, excluding each point itself.

| EMA checkpoint | MMD² to validation | Pair cosine distance | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Baseline 10k | 0.10624 | 0.26729 | 0.1074 | 0.0000 |
| Baseline 14k | 0.09970 | 0.26380 | 0.1992 | 0.0000 |
| R1 14k | 0.09945 | 0.25154 | 0.0547 | 0.0000 |
| Augmentation 14k | 0.09753 | 0.23381 | 0.1191 | 0.0000 |

The longer baseline improved both MMD² and precision. R1's small MMD² gain over that baseline came with much lower precision and a drop in pair spread. Augmentation got a lower MMD² but gave the strongest reduction in measured spread. The validation pair distance was 0.27664 in the earlier diagnostic using this same real draw. Recall was zero for these sample sizes and this feature representation. A larger evaluation or a different encoder could change that estimate. The samples and metrics together leave room to improve coverage. [EMA metrics](research-results/resolution64/study/seed28/metrics.csv) · [Kynkäänniemi et al., *Improved Precision and Recall Metric for Assessing Generative Models*](https://arxiv.org/html/1904.06991#S2)

The live baseline at 14k reached MMD² 0.09158, while the EMA baseline at the same step reached 0.09970. For R1, the live generator had MMD² 0.11015 despite getting more positive logits from its discriminator. We will keep measuring both and inspect the same latent inputs before choosing which weights to use in the comparison. [Live metrics](research-results/resolution64/study/seed28/live-metrics.csv)

## What another 4,000 baseline updates changed

The compact EMA baseline at 18k reached MMD² 0.08977. Precision fell from 0.1992 at 14k to 0.1289, pair distance fell from 0.26380 to 0.24168, and feature coverage fell from 0.0527 to 0.0371. Coverage uses the real neighbours to set the tolerance. For each real image feature vector x, let r₃(x) be the distance to its third nearest real neighbour.

```text
Coverage = fraction of real x with min over fake y of distance(x, y) ≤ r₃(x)
```

This measure remained above zero even when the recall estimate was zero. It measures coverage in one feature representation on a finite sample. The live generator at 18k passed the zero-logit threshold on 94.5% of its faces. The EMA pass rate was 0.4%. A long run can improve the distribution score while losing variety, and a high live acceptance rate does not resolve that trade-off. [Horizon metrics](research-results/resolution64/study/seed28-horizon/metrics.csv) · [Discriminator scores](research-results/resolution64/study/seed28-horizon/discriminator.csv) · [Naeem et al., *Reliable Fidelity and Diversity Metrics for Generative Models*](https://proceedings.mlr.press/v119/naeem20a.html)


## Next checkpoints to compare

The follow-up compares a continued compact baseline with a new 64 px generator that uses two convolutions per scale, bilinear upsampling and style-dependent weight demodulation. The discriminator architecture and adversarial loss are held fixed. This is a comparison of generator designs. If the new design improves the drawings, separate ablations are needed to attribute the improvement to filtering, demodulation or capacity. The existing [literature and sampling notes](64px-research.md) cover the source figures and the theory.

For the new block, let s be the style scale per input channel and W the convolution weight. The effective weight for one input channel i, output channel o and kernel location (u, v) is the styled weight divided by the L2 norm over all input channels and kernel locations for that output channel.

```text
styled[o,i,u,v] = W[o,i,u,v] × s[i]
norm[o]         = sqrt(sum over i,u,v of styled[o,i,u,v]² + ε)
effective       = styled / norm
```

We compute the same convolution by scaling the input channels first and dividing the output by norm before adding the bias. StyleGAN2 discusses the assumptions under which this normalisation controls the expected output variance. [Karras et al., StyleGAN2, §2 and Figure 2](https://arxiv.org/html/1912.04958#S2)

### Early check at equal updates

![Six-thousand-update comparison of the compact generator and the filtered demodulated generator on the same eight latents](research-figures/demod-6k.png)

*Both rows were trained at 64 × 64 and evaluated at ψ = 1. The lower row has cleaner eye and hair outlines in several columns. There are still repeated head shapes and colour patterns.*

| EMA model at 6k | MMD² to validation | Pair cosine distance | Precision | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Compact | 0.11991 | 0.28280 | 0.1016 | 0.0254 |
| Filtered and demodulated | 0.09949 | 0.22353 | 0.1406 | 0.0430 |

The candidate improved MMD², precision and coverage at this checkpoint. Its pair distance also fell, which matches the impression of recurring head shapes. The AUC against EMA fakes stayed above 0.98 for both discriminators. This is an intermediate result on one seed and leaves the 28k comparison open. [Matched 6k scores](research-results/resolution64/study/seed28-early-demod/metrics.csv) · [Discriminator scores](research-results/resolution64/study/seed28-early-demod/discriminator.csv)

### The clearer model also repeats faces

At 10k, the filtered and demodulated model had MMD² 0.07702 and pair cosine distance 0.24116. At the same update count the compact baseline had 0.10624 and 0.26729. The compact model eventually reached MMD² 0.08610 at 28k, with higher feature precision and coverage than the filtered model at 10k. These snapshots capture different trade-offs. The 64-tile shuffled review flagged one clear structural defect in 16 filtered-model faces. It flagged three in 16 compact 10k faces and four in 16 compact 28k faces. Ten filtered-model faces were marked uncertain. One assistant rated the panel. [Validation metrics](research-results/resolution64/study/seed28-candidate-10k/metrics.csv)

![Pairs of faces with matching difference hashes across three generator checkpoints](research-figures/repeated-portraits.png)

*Within each checkpoint, the four disjoint pairs were selected by the smallest hash differences. Hamming distance counts how many bits differ. A distance of zero can occur for two faces with visibly different colour or fine detail.*

In samples of 512 images each, there were 130,816 unordered pairs per group. With a threshold of at most three hash bits, we flagged 6 real validation pairs, 383 compact 10k pairs, 843 compact 28k pairs, and 976 filtered 10k pairs. There were zero exact pixel duplicates within each group. The selected filtered-model examples show almost the same pose and stylised features across different latent inputs. This is evidence of repetition among outputs. It leaves open whether any individual output resembles a training example. [Pair counts](research-results/resolution64/study/seed28-candidate-10k/repetition.csv)

To target this failure, a new continuation starts from the same filtered 10k checkpoint, with the same live weights, optimiser state and random streams. It adds a spread loss in early frozen SqueezeNet features. Let aᵦ,꜀ be the spatial mean in channel c for image b. The real and generated groups use the same calculation.

```text
spread[c] = sqrt(var across images of spatial means in channel c + ε)
G loss    = original adversarial loss + 0.25 × mean absolute spread difference
```

The comparison at 14k will test whether that extra term reduces repetition while retaining the cleaner contours. Colour or texture can also contribute to feature spread, so compare face structure and poses along with the scores. Earlier feature matching work motivates a comparison in feature space. This spread term is a project experiment. [Salimans et al., *Improved Techniques for Training GANs*, §3.1](https://arxiv.org/abs/1606.03498)

The matched 12k check was mixed. The spread arm raised feature precision from 0.2754 to 0.3691. Its coverage fell from 0.1367 to 0.0898, and it flagged 1,048 close-hash pairs compared with 816 in the control. In the grid, two distinct inputs to the spread arm produce almost the same light-brown-haired face. Matching channel-wise spread still leaves the distribution of poses unconstrained. This checkpoint favours the unmodified control for variety. [Matched 12k scores](research-results/resolution64/study/seed28-spread-12k/metrics.csv) · [Pair counts](research-results/resolution64/study/seed28-spread-12k/repetition.csv) · [Sample grid](research-results/resolution64/study/seed28-spread-12k/fixed-latents.png)

### Can sampling alone recover the variation?

Using the filtered 12k checkpoint, we extended the existing style formula beyond ψ = 1. If the average coordinate is 2 and the starting coordinate is 6, then ψ = 1.15 puts it at 6.6. This moves it away from the average. No training update is involved.

![Filtered 12k generator outputs with style scales of 1.00, 1.15 and 1.30](research-figures/style-extrapolation-12k.png)

*Eight fixed examples per row. Watch the second column. The eye and the adjacent contour become more distorted at the more extreme setting.*

| ψ | MMD² to validation | Pair cosine distance | Close-hash pairs |
| ---: | ---: | ---: | ---: |
| 1.00 | 0.06557 | 0.23652 | 816 |
| 1.15 | 0.06223 | 0.25362 | 813 |
| 1.30 | 0.06341 | 0.26626 | 800 |

The larger settings increased feature distance between faces and barely changed the number of repeated coarse patterns. Their MMD² gains come from a single checkpoint. Some defects became more visible, so a larger style scale alone leaves the anatomy and repetition issues open. [Extrapolation scores](research-results/resolution64/study/seed28-style-extrapolation/metrics.csv) · [Pair counts](research-results/resolution64/study/seed28-style-extrapolation/repetition.csv)

### A useful control at 14k

![Matched 14k spread and control arms plus the filtered control at 16k](research-figures/matched-spread-14k.png)

*The middle row adds the spread penalty. The 16k row has a few cleaner eyelids and several very similar faces across columns. At equal steps, the 14k control retained more measured variation than the spread arm.*

| EMA model | MMD² to validation | Precision | Coverage | Close-hash pairs |
| --- | ---: | ---: | ---: | ---: |
| Filtered control 14k | 0.05783 | 0.3340 | 0.2188 | 708 |
| Filtered with spread 14k | 0.06578 | 0.3418 | 0.1250 | 790 |
| Filtered control 16k | 0.05750 | 0.4336 | 0.2148 | 818 |

The unmodified 14k control is the stronger reference for variety at this stage. The 16k control increased precision and gave up some variety. Across these three groups, an exact RGB hash screen against all 13,647 train images found zero copies in 512 outputs per model. Only two outputs in the spread arm came within three bits of a training hash. The coarse hash screen cannot rule out resemblance. [Matched metrics](research-results/resolution64/study/seed28-spread-14k/metrics.csv) · [Training-neighbour screen](research-results/resolution64/study/seed28-spread-14k/training-neighbour-summary.csv)

![Luminance frequency spectra for real validation portraits and the three filtered model snapshots](research-figures/luminance-spectra-14k.png)

*A point is the mean share of each image's retained luminance power in that frequency bin. Low frequencies capture broader changes and high frequencies capture finer patterns. The lines mainly follow each other here, despite the visible geometry defects.*

We subtract each image's mean luminance, apply a Hann window and group the squared magnitudes of its 2D Fourier transform by frequency radius. We normalise each image over the retained bins and then average across the 512 images. This check compares the amount of detail at different scales. It discards phase and cannot tell whether an eyelid is in the right place. [Spectral values](research-results/resolution64/study/seed28-spread-14k/luminance-spectra.csv) · [Durall, Keuper and Keuper, *Watch Your Up-Convolution*](https://openaccess.thecvf.com/content_CVPR_2020/html/Durall_Watch_Your_Up-Convolution_CNN_Based_Generative_Deep_Neural_Networks_Are_CVPR_2020_paper.html)

### Style mixing as a follow-up

The next controlled arm starts from the filtered 14k snapshot. On half the training batches, draw a second latent z₂ on a separate random stream and switch to its mapped style at a randomly selected resolution boundary. Keep all other training hyperparameters fixed and test the models with one latent at ψ = 1.

```text
style[j] = mapping(z₁) for blocks before the boundary
style[j] = mapping(z₂) for blocks at or after the boundary
```

The original StyleGAN study used this idea to reduce correlations between styles at adjacent stages. Here the hypothesis is that the generator will learn more combinations of global features and details. The actual comparison will measure whole-sample variety and feature coherence. [Karras et al., *A Style-Based Generator Architecture for Generative Adversarial Networks*, §3.1 and Figure 3](https://arxiv.org/html/1812.04948#S3.SS1)

The matched 18k checkpoint showed a cleaner eye contour in the second fixed example. Coverage rose from 0.1328 to 0.1426, while MMD² went from 0.06099 to 0.07083 and close-hash pairs rose from 748 to 863. The sample and latent RNG states still match the control. This is an intermediate comparison, so we also evaluate both arms at 20k. [Matched 18k scores](research-results/resolution64/study/seed28-mix-18k/metrics.csv) · [First eight paired examples](research-results/resolution64/study/seed28-mix-18k/fixed-latents.png)

![Fixed 64 px portraits from the shared start, the 20k control and the 20k style-mixed arm](research-figures/mix-20k.png)

*The final row was trained with style mixing. All three rows use a single latent per image and ψ = 1 for sampling.*

| EMA model | MMD² to validation | Precision | Coverage | Close-hash pairs |
| --- | ---: | ---: | ---: | ---: |
| Shared 14k checkpoint | 0.05783 | 0.3340 | 0.2188 | 708 |
| Control 20k | 0.06573 | 0.3750 | 0.1465 | 1,120 |
| Style mixing 20k | 0.05920 | 0.4746 | 0.1699 | 904 |
| Real validation | | | | 6 |

At matched updates the mixing arm reduced the number of close pairs and improved the main feature metrics. It also had fewer visible problems in a new shuffled review of 24 portraits per group. The 14k starting checkpoint still covered more of the validation set. Four clear defects in the mixing group included an eye area crossed by a disconnected line and recurring distortion in a red-haired face. [Validation metrics](research-results/resolution64/study/seed28-mix-20k/metrics.csv)

The 20k style-mixed discriminator accepted 483 of 512 live samples and 12 of 512 EMA samples at the zero threshold. Its AUC was 0.833 against live samples and 0.997 against the EMA samples. The training-neighbour screen found zero exact copies or close hashes for all three sets of generated portraits. [Discriminator scores](research-results/resolution64/study/seed28-mix-20k/discriminator.csv) · [Training-neighbour screen](research-results/resolution64/study/seed28-mix-20k/training-neighbour-summary.csv)

A separate shuffled review compared the actual training weights with their EMA weights. Each group contained 16 portraits. The style mixing EMA had three clear defects and three uncertain portraits. The live version had four clear defects and five uncertain portraits. The control EMA had six and seven, while its live version had eight and eight. No validation portrait was flagged. The lower MMD² of the live control (0.05646) and the high discriminator acceptance of live style mixing both coexisted with more visually flagged cases in this panel. We keep the style-mixed EMA as the current candidate for visual fidelity and continue the matched comparison. [Live feature metrics](research-results/resolution64/study/seed28-weights-20k/live-metrics.csv)

#### The other images in a batch affect the score

We also put 16 validation images and 16 generated images in each batch, keeping both sets of 512 images fixed. The discriminator has a minibatch spread channel, so each image can receive a different score when its neighbours change. At 20k, the style mixing EMA pass rate rose from 2.3% in separate batches to 19.5% in mixed batches. AUC changed from 0.997 to 0.964. The live generator pass rate rose from 94.3% to 99.2%, while AUC fell from 0.833 to 0.662. The live discriminator accepts nearly every generated image at zero in this mixed setup. Its scores still rank real and fake images better than chance. [Separate-batch scores](research-results/resolution64/study/seed28-horizon-28k/discriminator.csv) · [Mixed-batch scores](research-results/resolution64/study/seed28-horizon-28k/discriminator-mixed-batches.csv)

Compare the new checkpoints on the same validation images and random inputs. Review equally sized, shuffled sets of generated and held-out real anime portraits. Score a major structural defect only when the visible evidence supports it, including an eye or mouth that breaks across a feature boundary or a visibly incoherent face contour. Record occlusions separately. Require the improvement to hold across the random grid, and check close pairs among outputs as well as close training neighbours. Repeated outputs can signal a narrow generator distribution even when individual images look good. Keep test images for the final comparison. [Arora and Zhang, *Do GANs actually learn the distribution? An empirical study*](https://arxiv.org/abs/1706.08224)

### More updates can trade variety for detail

![The first eight fixed portraits from the filtered generator at 14k, 18k and 20k](research-figures/filtered-progress-20k.png)

*At 20k, several hair and jaw contours are more defined. The two blue-haired faces in the bottom row share almost the same pose and expression.*

| Control checkpoint | MMD² to validation | Coverage | Close-hash pairs |
| --- | ---: | ---: | ---: |
| 14k | 0.05783 | 0.2188 | 708 |
| 18k | 0.06099 | 0.1328 | 748 |
| 20k | 0.06573 | 0.1465 | 1,120 |
| Real validation | | | 6 |

The reference came from independent validation images. A severe defect in the 20k group visibly blends the eyes with the hair. The 14k checkpoint had fewer clear defects and higher coverage in this check, so we use it as the shared starting point.

### Let early layers contribute directly to the picture

The filtered model sends a face through every synthesis layer before any feature becomes RGB. In StyleGAN2 Figure 7b, several resolutions each produce an RGB contribution. For example, a 16 px layer could establish a dark outline and a 64 px layer could finish the eyelids. Bilinear upsampling brings both to the final grid. This is a hypothesis about how the layers may specialise. The projections can learn to share the work in other ways. [Karras et al., StyleGAN2, §4.1 and Figure 7](https://arxiv.org/html/1912.04958#S4.SS1)

```text
RGB₄ = projection₄(features₄)
RGBᵣ = upsample(RGBᵣ/₂) + projectionᵣ(featuresᵣ),  r ∈ {8, 16, 32, 64}
image = tanh(RGB₆₄)
```

For this experiment, the original 64 px RGB layer keeps its weights and the four new projections start at zero. The first generated images are exactly the same as the 14k checkpoint. The new paths begin to contribute as they receive gradients. The continuation inherits the old optimizer state for existing weights and uses Adam with the same settings for the new weights. The discriminator, starting images, and batch and latent sequences match the control. This isolates the addition of the RGB paths within our small model.

At 16k, the RGB arm reached MMD² 0.06550, coverage 0.1875 and 892 close-hash pairs. Its matched control reached 0.05750, 0.2148 and 818 pairs. The first snapshot gives little evidence that the new paths help on this run. [Matched 16k scores](research-results/resolution64/study/seed28-rgb-skip-16k/metrics.csv) · [Paired examples](research-results/resolution64/study/seed28-rgb-skip-16k/fixed-latents.png)

![Matched 20k portraits from the control, style mixing and multiscale RGB arms](research-figures/matched-style-and-rgb-20k.png)

*The RGB row has several plausible crops. The second, third and eighth portraits also repeat a visible deformation around the eyelids.*

At 20k, the RGB arm lowered MMD² to 0.05653, with precision 0.3262 and 1,129 close-hash pairs. The style-mixed EMA had six major and three uncertain cases in the same panel. One of the 24 real validation crops did not contain a visible face. We recorded that separately from structural errors. The RGB arm improved the distribution score, while its repeated distortions remain visible in the new sample. [Matched metrics](research-results/resolution64/study/seed28-matched-20k/metrics.csv)

### What the longer run buys

![Matched samples from compact and filtered 28k generators and the style mixing 20k generator](research-figures/matched-horizon-28k.png)

*The first two rows have the same number of updates. The brown faces in the fourth and fifth columns of the filtered row are close in pose, and the red-haired face recurs in the third and eighth columns.*

At equal 28k steps, the filtered generator lowered MMD² from 0.08610 to 0.05207 and increased coverage from 0.0703 to 0.2148 relative to the compact generator. Its close-hash pairs increased from 843 to 1,150. The style mixing checkpoint at 20k had 904 close pairs and higher precision than the filtered 28k checkpoint. The direct style-mixing continuation to 28k will test the two under the same budget. [Feature metrics](research-results/resolution64/study/seed28-horizon-28k/metrics.csv) · [Pair counts](research-results/resolution64/study/seed28-horizon-28k/repetition.csv)

![Fixed 64 px portraits from the 24k control and style mixing at 24k and 20k](research-figures/mix-24k.png)

The style mixing continuation reached MMD² **0.04725** and coverage **0.2813** at 24k. The 24k control reached 0.04867 and 0.2090. Mixing also produced 1,234 close-hash pairs versus 946 for the control at this step. Repetition can increase even while more of the validation feature neighbourhoods are covered. [Matched 24k metrics](research-results/resolution64/study/seed28-mix-24k/metrics.csv) ·  · [Pair counts](research-results/resolution64/study/seed28-mix-24k/repetition.csv)

After extending both arms to 28k, the style mixing model reached MMD² 0.04367, precision 0.4863 and coverage 0.2285. The filtered control reached 0.05207, 0.4219 and 0.2148. The two close-pair counts were 1,103 and 1,150. The filtered control had seven near hashes in the training-neighbour screen and zero exact matches. None of the style mixing samples had a near or exact training match by this screen. [Matched 28k metrics](research-results/resolution64/study/seed28-matched-28k/metrics.csv) · [Training-neighbour screen](research-results/resolution64/study/seed28-matched-28k/training-neighbour-summary.csv)

### What could a discriminator look at next?

A second direction is to let a discriminator look at learned feature maps at several scales. Theorem 1 in *Projected GANs* applies the optimal-discriminator argument to each fixed feature projection Pₗ. For the ideal minimax objective, the optimal generator matches the distribution of each projection. The authors use fixed pretrained features with a trainable head at each scale. [Sauer et al., *Projected GANs Converge Faster*, Equation 2 and Theorem 1](https://proceedings.neurips.cc/paper/2021/file/9219adc5c42107c4911e249155320648-Paper.pdf) · [Authors' supplementary proof](https://www.cvlibs.net/publications/Sauer2021NEURIPS_supplementary.pdf)

```text
Dₗ*(y) = p_real,ℓ(y) / [p_real,ℓ(y) + p_fake,ℓ(y)]
```

Here p_real,ℓ and p_fake,ℓ are the densities of the real and generated distributions after Pₗ, evaluated at y. Imagine two heads that each see just one eye as open or closed. Real faces open both eyes or close both. Generated faces open exactly one eye. Each head sees the same 50% open rate, even though the joint configurations differ. This is why a useful feature map needs to retain spatial relationships, alongside any head that examines local lines. [Authors' architecture and sample videos](https://sites.google.com/view/projected-gan)

We start a pilot from the style mixing 20k checkpoint. It retains the image discriminator and adds a lightweight classifier on the spatial features of the same frozen SqueezeNet encoder used in earlier feature experiments. The classifier reduces its feature maps to a 4 × 4 grid and produces one logit. It learns independently of the image discriminator. The generator sees both signals. The auxiliary signal has a pilot weight of 0.25, and the comparison uses the same 4,000-step continuation for both arms. This is a small adaptation of the projection idea. The full paper uses several feature scales and extra mixing operations.

```text
G loss = mean softplus(−D_image(G(z)))
       + 0.25 × mean softplus(−D_features(P(G(z))))
```

At 22k, after 2,000 updates with the extra classifier, MMD² reached 0.04402 and precision reached 0.5605. The matched style-mixing control reached 0.05246 and 0.3945 respectively. Coverage rose from 0.1875 to 0.2656. The extra classifier still separated real validation faces from every EMA generator sample at the zero threshold, with AUC 0.994. The two close-pair counts were 1,332 for the control and 1,382 with the auxiliary classifier. The early checkpoint improves the feature metrics and leaves repetition open. [Paired samples](research-results/resolution64/study/seed28-projected-22k/fixed-latents.png) · [Feature metrics](research-results/resolution64/study/seed28-projected-22k/metrics.csv) · [Auxiliary classifier scores](research-results/resolution64/study/seed28-projected-22k/discriminator-projected.csv)

![Fixed 64 px portraits from the 24k control, style mixing and projected classifier arms](research-figures/projected-24k.png)

*The last row has several cleaner outlines, alongside a second portrait with a broken eye contour. The grid is the first eight latent samples for each model.*

| EMA model at 24k | MMD² to validation | Precision | Coverage | Close-hash pairs |
| --- | ---: | ---: | ---: | ---: |
| Filtered control | 0.04867 | 0.4316 | 0.2090 | 946 |
| Style mixing | 0.04725 | 0.4648 | 0.2813 | 1,234 |
| Style mixing with auxiliary classifier | 0.03963 | 0.6211 | 0.2871 | 995 |
| Real validation | | | | 6 |

The two arms shared both random streams through 24k. The original image discriminator classified 0 of 512 EMA samples as real in separate batches. The auxiliary classifier classified 1 of 512 as real, with AUC 0.993. Across the full train array, none of this arm's 512 images matched a training image by exact RGB or by the close-hash threshold. The model improved on several checks and still produces repeated faces and weak eye contours.

### Sharper portraits and a recurring mistake

![Fixed portraits from both 28k controls and the auxiliary classifier run at 24k and 28k](research-figures/projected-28k.png)

| EMA checkpoint | MMD² to validation | Precision | Coverage | Close-hash pairs |
| --- | ---: | ---: | ---: | ---: |
| Filtered control 28k | 0.05207 | 0.4219 | 0.2148 | 1,150 |
| Style mixing 28k | 0.04367 | 0.4863 | 0.2285 | 1,103 |
| Auxiliary classifier 24k | 0.03963 | 0.6211 | 0.2871 | 995 |
| Auxiliary classifier 28k | 0.03383 | 0.6445 | 0.2949 | 1,298 |
| Real validation | | | | 6 |

The 28k auxiliary model leads on the feature metrics and produces more close pairs than its 24k checkpoint. At 28k, one face has distorted contours through the eye and jaw, and another has an irregular eye outline. One real reference was photo-like and was recorded separately. The 24k auxiliary checkpoint is the current visual candidate because it has fewer repeats and the lower flagged count in this same panel. All the comparisons here use one training seed. A second training seed has started with the same prepared data splits.

Neither discriminator accepted an EMA output from the 28k auxiliary model at the zero threshold in separate batches. They ranked real validation images above those generated outputs with AUC 0.9996 for the image head and 0.9986 for the auxiliary head. The exact and near-hash training-neighbour counts were both zero. The feature improvements and the visible problems are measured independently of whether the model's own discriminators accept a drawing. [Image discriminator](research-results/resolution64/study/seed28-projected-28k/discriminator.csv) · [Auxiliary classifier](research-results/resolution64/study/seed28-projected-28k/discriminator-projected.csv) · [Training-neighbour screen](research-results/resolution64/study/seed28-projected-28k/training-neighbour-summary.csv)

### Let a discriminator compare two portraits

A blind grid with a separate latent draw exposed a limitation of the close-hash screen. The two inputs below give visually similar faces within each row. The hash differs by 20 bits in the first row and 11 in the second, both above the three-bit threshold. Hair colour, highlights and small changes in the outline can alter the hash while the pose and facial layout recur. The figure shows two selected examples. It cannot estimate the frequency of this failure.

![Two different latent inputs yield similar faces across two trained generators](research-figures/verified-repeat-portraits.png)

A generator can draw coherent faces while overlooking some poses or expressions. Suppose 20% of the real portraits have a pose that the generator never makes. In one draw that pose appears with probability 0.20 in the real set. In two independent draws the probability that it appears at least once rises to 0.36. The generated probability stays at zero.

```text
P(at least one portrait in S among m draws) = 1 − (1 − P(S))ᵐ
```

PacGAN presents several real images together or several generated images together. Its ideal analysis compares the product distributions Pᵐ and Qᵐ. Theorem 2 describes how much their total variation can grow under a specified mode-collapse constraint. Figure 1 shows how the model joins samples at its input. The result concerns an optimal classifier with a 0–1 loss. Our finite neural heads learn with logistic loss and style mixing shares its cut across a training batch. [Lin et al., *PacGAN*, Figure 1 and Theorem 2](https://proceedings.neurips.cc/paper/2018/file/288cc0ff022877bd3df94bc9360b9c5d-Paper.pdf) · [Authors' illustrated explanation](https://homes.cs.washington.edu/~sewoong/pacgan.html)

The pilot starts from the 24k auxiliary checkpoint. It keeps the image discriminator and the single-portrait auxiliary classifier. A new classifier concatenates two frozen 128-channel feature maps and outputs one score per pair. Each update still uses 32 real and 32 generated images. The new head receives 16 real pairs and 16 generated pairs. It gives an extra signal to the generator with weight 0.15. The continuation from the same checkpoint without the new head supplies the 28k control. This tests the extra paired objective as a whole, including the added classifier capacity.

```text
G loss = L_image + 0.25 × L_single + 0.15 × L_pair
L_pair = mean softplus(−D_pair(concat(P(G(z₁)), P(G(z₂)))))
```

Image realism and repetition remain separate checks. The pair head's threshold measures its own acceptance of complete pairs. The validation grid, close-image pairs and training neighbours still use the individual generated portraits.

At 26k, the paired head reduced the number of close-hash pairs from 1,760 to 1,345 and increased feature coverage from 0.2813 to 0.3086 at the same update count. MMD² rose from 0.04194 to 0.04807. Similar dark-haired faces remain visible in the paired arm's fixed grid. The paired head classified zero of 256 EMA pairs as real at the zero threshold. [Matched 26k metrics](research-results/resolution64/study/seed28-packed-26k/metrics.csv) · [Fixed examples](research-results/resolution64/study/seed28-packed-26k/fixed-latents.png) · [Pair-head scores](research-results/resolution64/study/seed28-packed-26k/discriminator-packed.csv)

![Portraits from the shared 24k checkpoint and the two continuations at 28k](research-figures/packed-28k.png)

| Model at 28k | MMD² to validation | Coverage | Close-hash pairs | Close by both checks |
| --- | ---: | ---: | ---: | ---: |
| Single-portrait auxiliary | 0.03383 | 0.2949 | 1,298 | 1,294 |
| With paired auxiliary | 0.03854 | 0.3066 | 1,593 | 1,556 |

By 28k, the direction of the close-hash result had reversed. The packed arm kept slightly higher feature coverage and produced more close pairs and the same number of clear visual defects as the control. It produced three close hashes against training images and zero exact RGB matches. The pair classifier accepted zero of its 256 EMA pairs. Both arms used matching random streams.

### A second seed changes which defects recur

![Filtered 64 px portraits at 10k for two training seeds and the same latent inputs](research-figures/second-seed-10k.png)

The replication uses the same train and validation splits. Changing the training seed changes weight initialization and the train sample and latent streams. The evaluation uses the same 512 validation portraits and latent inputs for both seeds.

| Filtered checkpoint at 10k | MMD² to validation | Coverage | Close-hash pairs | Live / EMA acceptance |
| --- | ---: | ---: | ---: | ---: |
| Training seed 28 | 0.07702 | 0.0527 | 976 | 2.7% / 0.0% |
| Training seed 29 | 0.06034 | 0.1250 | 589 | 89.3% / 3.1% |
| Real validation | | | 6 | |

The second seed improves the feature scores at this checkpoint and produces more major defects in this small review. The second discriminator's AUC is 0.698 against live samples and 0.993 against EMA. The live threshold numbers vary sharply between seeds. Repeated defects among the generated examples also limit the number of independent visual observations. These are early generator checkpoints. The auxiliary and paired results still come from seed 28. [Metrics](research-results/resolution64/study/seed29-baseline-10k-replication/metrics.csv) ·  · [Discriminator scores](research-results/resolution64/study/seed29-baseline-10k-replication/discriminator.csv)

At 14k, seed 29 reached MMD² 0.05158 and 422 close-hash pairs. Seed 28 reached 0.05783 and 708 pairs. A new 24-portrait panel recorded seven clear and eight uncertain cases for seed 29, and four clear and eighteen uncertain cases for seed 28. Both discriminators accepted zero of their EMA portraits. Live acceptance in seed 29 fell from 89.3% at 10k to 2.3% at 14k. The 14k checkpoint is the starting point for the seed 29 style-mixing continuation.

The repetition table also checks proximity in Inception feature space. Normalize each embedding to unit length and calculate 1 minus the dot product. The cutoff is the first percentile among pairs of real validation images. In this evaluation it is about 0.1586, so roughly 1,309 of the 130,816 real pairs fall within it. The table counts generated pairs under that same cutoff and pairs that also meet the close-hash rule. This quantifies low feature distance. The visible structure and the repeat examples still need their own review. [Pair counts](research-results/resolution64/study/seed29-baseline-10k-replication/repetition.csv)

### Give broken lines a local score

The most persistent clear defects are local. An eye can blend into nearby hair or a mouth can lose its outline while the face still looks plausible at a glance. The PatchGAN discriminator in pix2pix assigns scores to overlapping regions. Isola et al. compare several patch sizes in their paired translation setting. Here we borrow the local scoring idea for an unconditional generator. The full-image discriminators keep responsibility for the wider composition. [Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks*, §3.2.2 and Table 2](https://openaccess.thecvf.com/content_cvpr_2017/papers/Isola_Image-To-Image_Translation_With_CVPR_2017_paper.pdf)

The local head reads the same frozen feature maps and returns an 8 × 8 grid of logits. An interior logit can see up to 31 × 31 input pixels. The effective field grows with each convolution or pool according to its kernel width k and input stride j. A 3 × 3 head convolution adds two strides to the 23-pixel field of the deepest feature path. The 1 × 1 logit layer leaves that field unchanged.

```text
r_out = r_in + (k − 1) × j_in
j_out = stride × j_in
G loss = L_image + 0.25 × L_single + 0.15 × mean over patches softplus(−D_patch)
```

This pilot starts from the same 24k checkpoint as the paired experiment. A local head can improve contours while leaving the model's preferred poses intact. The comparison tracks both issues and reports patch acceptance separately from image acceptance.

![Eight generated faces and the local discriminator logits over each face](research-figures/patch-logits-26k.png)

*Each coloured cell represents a score at the centre of an overlapping receptive field. Blue favours real and red favours generated. The image labels use the separate full-image discriminator.*

After 2,000 updates, the local arm had 1,071 close-hash pairs, compared with 1,760 in the matched control. The Inception-only proximity count rose from 17,663 to 18,266. MMD² reached 0.04662 for the local arm and 0.04194 for the control. The second portrait in the grid still has a broken line across the eye area. [Matched 26k metrics](research-results/resolution64/study/seed28-patch-26k/metrics.csv) · [Fixed portraits](research-results/resolution64/study/seed28-patch-26k/fixed-latents.png) · [Pair checks](research-results/resolution64/study/seed28-patch-26k/repetition.csv)

At this checkpoint, the full-image discriminator accepted zero of 512 EMA portraits. The local head accepted 43.6% of the 32,768 generated positions and 61.4% of real positions, with AUC 0.629. The positions share pixels and give correlated scores. The second example has an image logit of −6.67 even though 30 of its 64 local positions score above zero. [Image scores](research-results/resolution64/study/seed28-patch-26k/discriminator.csv) · [Patch scores](research-results/resolution64/study/seed28-patch-26k/discriminator-patch.csv)

![Matched 28k portraits with and without the local head, alongside the shared 24k start](research-figures/patch-28k.png)

| EMA checkpoint | MMD² to validation | Coverage | Close-hash pairs | Close in Inception space |
| --- | ---: | ---: | ---: | ---: |
| Shared 24k start | 0.03963 | 0.2871 | 995 | 18,917 |
| Single-portrait auxiliary 28k | 0.03383 | 0.2949 | 1,298 | 15,952 |
| With local auxiliary 28k | 0.03389 | 0.3359 | 1,104 | 19,713 |
| Real validation | | | 6 | 1,309 |

The local arm improved the clear-defect count and coverage at equal updates. Its MMD² and total number of flagged portraits were close to those of the 28k control. Repetition went down under the close-hash check and up under the feature proximity check. This is consistent with visible recurrence in the generated sheet. No generated portrait had a near or exact training match by the screen. The image discriminator accepted zero of 512 EMA portraits. The local head accepted 14.8% of EMA positions and 35.9% of real positions, with AUC 0.662. Both seed 29 continuations have started from the same 20k style-mixing checkpoint to check the effect of the single-portrait auxiliary signal before repeating the local-head comparison.

The seed 29 style-mixing checkpoint at 20k reached MMD² 0.05131 and coverage 0.3145. Seed 28 reached 0.05920 and 0.1699. Seed 29 produced 521 close-hash pairs and 19,912 close-feature pairs, versus 904 and 17,960 for seed 28. In the eight fixed examples, the distorted dark-haired face repeats in the seed 28 row and a lower face contour breaks in the seventh seed 29 portrait. This is a visual check of the shared starting points, with the controlled auxiliary comparison in progress. [20k metrics](research-results/resolution64/study/seed29-mix-20k-replication/metrics.csv) · [Pair counts](research-results/resolution64/study/seed29-mix-20k-replication/repetition.csv) · [Fixed portraits](research-results/resolution64/study/seed29-mix-20k-replication/fixed-latents.png)

### Move coarse styles toward the centre

The 28k local-head checkpoint still draws some mouths and eyes with broken contours. A sampling change can test how much of that problem comes from the styles fed to the generator. The original StyleGAN authors applied truncation to the early resolutions for their Figure 2. This moves the corresponding styles toward their mean while sending the original styles to later layers. [Karras, Laine and Aila, *A Style-Based Generator Architecture for Generative Adversarial Networks*, Figure 2 and Appendix B](https://users.aalto.fi/~laines9/publications/karras2019cvpr_paper.pdf) · [Kynkäänniemi et al., *Improved Precision and Recall Metric*, Appendix C](https://proceedings.neurips.cc/paper_files/paper/2019/file/0234c510bc6d908b28c70ff313743079-Paper.pdf)

```text
w = mapping(z)
centre = mean of 2,048 independently drawn mapped styles
w_ψ = centre + ψ × (w − centre)
Cov(w_ψ) = ψ² × Cov(w) for a fixed centre
```

For example, with centre 2 and style coordinate 6, ψ = 0.75 gives 5. In the full condition every layer uses the adjusted style. In the coarse condition only the first six layers at resolutions 4, 8 and 16 do. The 32 and 64 layers use the original style. Reduced variance in the styles does not specify the variance or structure of the drawn faces, since synthesis is nonlinear.

The sweep uses identical EMA weights, 512 fixed latents from seed 1028, a centre draw from seed 828 and the usual validation draw from seed 173. It compares full and coarse truncation at ψ = 0.90 and 0.75 with ψ = 1. The separate training comparisons use ψ = 1.

![The same eight latents under five sampling settings for the 28k local-head model](research-figures/patch-style-truncation.png)

| Sampling setting | MMD² to validation | Precision | Close-hash pairs | Close in Inception space |
| --- | ---: | ---: | ---: | ---: |
| ψ = 1.00 | 0.03389 | 0.5762 | 1,104 | 19,714 |
| Full ψ = 0.90 | 0.03780 | 0.6367 | 1,133 | 26,286 |
| Full ψ = 0.75 | 0.04573 | 0.7227 | 1,672 | 38,521 |
| Coarse ψ = 0.90 | 0.03572 | 0.6387 | 956 | 23,397 |
| Coarse ψ = 0.75 | 0.04187 | 0.7207 | 1,284 | 31,921 |
| Real validation | | | 6 | 1,309 |

In the coarse condition, the strongest repeated eye and jaw defects still appear. The real panel includes one crop with no visible face, recorded separately. The untruncated setting has the lowest MMD². Coarse ψ = 0.90 has the fewest close hashes and a higher number of feature-close pairs than ψ = 1. The image discriminator accepts zero of 512 portraits for all five settings. Direct inspection and these metrics support keeping ψ = 1 as the main comparison setting.

### Repeat the single-portrait auxiliary trial

![Fixed latents from both 24k auxiliary experiments and their respective controls](research-figures/auxiliary-24k-two-seeds.png)

The control and auxiliary run for each seed fork from that seed's 20k checkpoint. At 24k, we verified that the two arms within each seed had identical sample and style RNG states. One validation crop had no visible face and was recorded separately.

| Training seed and 24k arm | MMD² to validation | Precision | Coverage | Close-hash pairs | Close in Inception space |
| --- | ---: | ---: | ---: | ---: | ---: |
| 28, style mixing | 0.04725 | 0.4648 | 0.2813 | 1,234 | 16,115 |
| 28, plus auxiliary | 0.03963 | 0.6211 | 0.2871 | 995 | 18,917 |
| 29, style mixing | 0.03468 | 0.3555 | 0.3145 | 845 | 11,966 |
| 29, plus auxiliary | 0.03888 | 0.5254 | 0.3281 | 543 | 19,700 |

The auxiliary head increased precision and lowered close-hash counts in both seeds. Feature-close counts increased in both. On seed 29, five latent indices lost a clear defect and none gained one. The total flagged count for that seed went from 19 to 20 as more portraits fell into the uncertain category. MMD² decreased on seed 28 and increased on seed 29.

All four image discriminators accepted zero of 512 corresponding EMA portraits in separate batches. Each auxiliary head accepted one. The seed 29 comparison with the local patch head starts from its auxiliary 24k checkpoint, matching the seed 28 protocol. [Image discriminator scores](research-results/resolution64/study/seed29-auxiliary-24k-two-seeds/discriminator.csv) · [Auxiliary scores](research-results/resolution64/study/seed29-auxiliary-24k-two-seeds/discriminator-projected.csv)

### Draw from two independently trained generators

The generators from seeds 28 and 29 repeat different poses. A mixture can take advantage of that difference. For two independent draws from an equal mixture, the pair comes from source A twice with probability 1/4, source B twice with probability 1/4, and different sources with probability 1/2. AdaGAN also combines generator distributions and trains later components on reweighted data. Our trial uses two existing checkpoints and keeps their weights fixed. [Tolstikhin et al., *AdaGAN: Boosting Generative Models*, §2](https://proceedings.neurips.cc/paper/2017/file/d0010a6f34908640a4a6da2389772a78-Paper.pdf)

```text
P_mix = (P_A + P_B) / 2
q_mix = q_A / 4 + q_B / 4 + q_cross / 2
```

Here q is the probability that two independent images pass a specified closeness rule. For example, if each source produces 1% close pairs and cross-source pairs are close 0.2% of the time, the mixture gives 0.6%. The close-pair threshold still determines what kinds of repetition the calculation can see.

We use the seed 28 local-head checkpoint at 28k and seed 29 single-portrait auxiliary checkpoint at 24k. For the empirical comparison a seeded permutation assigns exactly 256 distinct latent indices to each source, with ψ = 1 throughout. Every draw is one native 64 px portrait from one source. The discriminator scores apply to each source's own classifier.

![The first eight draws from both source generators and their balanced mixture](research-figures/balanced-mixture.png)

| Configuration | MMD² to validation | Coverage | Close-hash pairs | Close in Inception space |
| --- | ---: | ---: | ---: | ---: |
| Seed 28, local 28k | 0.03389 | 0.3359 | 1,104 | 19,714 |
| Seed 29, auxiliary 24k | 0.03888 | 0.3281 | 543 | 19,700 |
| Balanced mixture | 0.03415 | 0.3867 | 397 | 16,254 |
| Real validation | | | 6 | 1,309 |

The mixture increased feature coverage and reduced repetition under both proximity rules. One real reference was marked with a clear defect under the same visual rubric. The mixture had one close training hash and zero exact RGB matches. This supports the mixture as an optional way to draw more varied samples from the two saved generators. Individual samples retain the visual quality of their source.

### Repeat the local-head comparison

![The same latent inputs for both 28k local-head runs and their controls](research-figures/patch-28k-two-seeds.png)

Each seed starts from its own 24k auxiliary checkpoint. The matched 28k checkpoints have identical sample and style RNG states within each seed. One validation crop has no visible face and is counted separately.

| Training seed and 28k arm | MMD² to validation | Coverage | Close-hash pairs | Close in Inception space |
| --- | ---: | ---: | ---: | ---: |
| 28, single-portrait auxiliary | 0.03383 | 0.2949 | 1,298 | 15,953 |
| 28, plus local head | 0.03389 | 0.3359 | 1,104 | 19,714 |
| 29, single-portrait auxiliary | 0.03320 | 0.3730 | 819 | 15,401 |
| 29, plus local head | 0.03578 | 0.3379 | 728 | 14,914 |
| Real validation | | | 6 | 1,309 |

Close-hash counts decreased in both seeds. Feature proximity and coverage moved in different directions across the two seeds. The earlier reduction in clear defects on seed 28 reversed in this panel. On seed 29, five latent indices lost a clear defect and six gained one. This leaves the case for a local head as a general fix for face geometry unresolved. The full-image discriminators accepted zero of 512 EMA samples in each group. The seed 29 local head accepted 25.5% of generated positions, and its full-image discriminator accepted 72.1% of live portraits at the zero threshold. These decisions describe the trained classifiers.

## How close can two portraits be?

Put two repeated portraits next to each other and look past their hair colour. The eyebrows, jaw and angle of the head can recur even when the pixel hashes differ. A generator can respond to a diversity loss by varying easy details, so we need to check the resulting images as well as the distance it learns.

![A sparse ring of training points and sampled output from a GAN, BourGAN, and Normalized Diversification](https://arxiv.org/html/1904.03608v3/img_src/donut-demo.png)

*In this synthetic example, a model can draw valid points on the ring and still miss much of it. Figure 1 from Liu et al., alongside their explanation of the sparse-ring example. [Normalized Diversification, Figure 1](https://arxiv.org/html/1904.03608#S1.F1)*

Liu et al. compare each normalised pair distance in latent space with the corresponding normalised output distance. Mao et al. use the ratio of output distance to latent distance to encourage variation in conditional generation. In our unconditional pilot, we use a fixed reference from real portraits. It tells us both how close an unusually similar pair can be and how often those small distances occur in a sample of the training set. [Liu et al., §3 and Eq. 4](https://arxiv.org/html/1904.03608#S3) · [Mao et al., *Mode Seeking Generative Adversarial Networks*, §3.2](https://arxiv.org/html/1903.05628#S3.SS2)

Pass each portrait through the frozen SqueezeNet block and average its feature map into a 4 × 4 grid. Flatten the grid and scale it to length one to get a vector `h(x)`. Each cell keeps a rough location in the image. The dot product measures how well the directions of two such vectors agree.

```text
d(x, y) = max(0, 1 − h(x) · h(y))
τ = 5th percentile of training pair distances
c_real = average over training pairs of max(0, τ − d)
c_fake = average over generated batch pairs of max(0, τ − d)
L_close = max(0, c_fake − c_real) / τ
G loss = existing generator loss + 0.5 × L_close
```

For a simple example, let τ be 0.10 and take three pair distances of 0.02, 0.09 and 0.20. Their shortfalls are 0.08, 0.01 and zero, with a mean of 0.03. If the mean shortfall of real pairs were 0.01, `L_close` would be `(0.03 − 0.01) / 0.10 = 0.20`. This leaves room for naturally similar portraits. It can still reward variation that misses anatomy, such as differences in the background, so the visual review remains necessary.

On the project data, the 512 training portraits from seed 5083 yielded 130,816 unordered pairs, τ = 0.112380 and `c_real` = 0.000571. A generated batch of 32 adds 496 pairs per update. Both arms resume the seed 29 single-portrait checkpoint at 28,000 updates, with the same optimiser and sample and style streams. The control continues with its original objective. The new arm adds the term to the generator loss and keeps both discriminators' objectives. The SqueezeNet distance is also inspected because it shows whether the loss moved the quantity it was designed to move.

### The first 2,000 extra updates

![Portraits generated at 30k from the same eight latent inputs with and without the close-pair loss](research-figures/close-pair-30k.png)

![Cumulative fraction of real and generated pairs by SqueezeNet cosine distance, with the training threshold marked](research-figures/close-pair-distances-30k.png)

*Read the height of each curve at the dashed line. At that distance, 6.0% of validation pairs and 13.4% of close-pair model pairs fall at or below the training threshold. The control reaches 14.3%.*

| 30k arm | MMD² | Precision | Coverage | Close hashes | Close in Inception |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched control | 0.03685 | 0.5371 | 0.3652 | 753 | 14,700 |
| Close-pair loss | 0.03328 | 0.4707 | 0.3418 | 697 | 12,042 |
| Real validation | | | | 6 | 1,309 |

The training loss was 0.06111 before weighting on the first combined update and its median across 41 logged updates was 0.04547. Both checkpoints have identical data and style RNG states. Repetition fell under three distance rules. Both full-image discriminators accepted zero of 512 EMA samples. The auxiliary heads accepted 10 of 512 for the control and one of 512 for the new arm. The validation panel includes one crop with no visible face. The training-neighbour screen found five close hashes with no exact RGB matches for the new arm. Their mean absolute RGB differences span 45.2 to 61.5 on the 0–255 scale.

The seed 28 repeat starts from its own 28k single-portrait auxiliary checkpoint. The control makes the same broken eye and face outline at four distinct latent inputs. The new arm changes that recurring shape and still has four clear defects. It lowers close hash pairs from 1,134 to 888 and SqueezeNet close pairs from 21,731 to 19,323. Inception close pairs increase from 18,719 to 22,639. MMD² rises from 0.03831 to 0.04386, and coverage falls from 0.3516 to 0.3086. Both full-image classifiers accept zero of each arm's 512 EMA portraits.

## Can the discriminator redraw the layout?

Imagine that the discriminator can spot a synthetic texture in a fringe and use it to classify a face. That shortcut says little about where the eyes should sit. FastGAN adds a second job for the discriminator. Small decoders reconstruct a resized real image and a crop from its intermediate features. The authors illustrate the two training branches and show reconstructions in their appendix. [B. Liu et al., *Towards Faster and Stabilized GAN Training for High-fidelity Few-shot Image Synthesis*, Figure 4 and Eq. 2](https://arxiv.org/html/2101.04775#S3.F4) · [Appendix F, author reconstructions](https://arxiv.org/html/2101.04775#A6)

Our pilot takes the main discriminator's 64-channel 4 × 4 feature map from a real portrait and uses one small decoder to produce 16 × 16 RGB. Its target is the same real portrait with each 4 × 4 block averaged to one pixel. For instance, a light feature at the bottom of a dark fringe affects the corresponding target pixel. The decoder needs the discriminator's features to localise that brightness. The training change adds the average absolute pixel error to the discriminator objective. The generator still learns through the adversarial scores.

```text
target(x) = average-pool the real 64 × 64 portrait to 16 × 16
prediction(x) = decoder(discriminator features of x)
L_recon = mean over real images and pixels of |prediction(x) − target(x)|
D loss = original discriminator loss + 0.5 × L_recon
```

This pilot uses the same seed 29 28k starting checkpoint and keeps the single-portrait auxiliary classifier weight at 0.25. A decoder can predict only a generic face template. Compare its validation error with a constant training median portrait and with reconstructions assigned to the wrong images. Learning that auxiliary task can still leave the generated eyes and linework unchanged.

![Eight real validation portraits at 16 px above the corresponding discriminator decoder predictions](research-figures/discriminator-reconstruction-30k.png)

*At 30k, the decoder matches most coarse eye positions, head shapes and palettes in these eight images. The reconstruction omits detail that is visible at 64 px.*

At 30k, the decoder's mean absolute error on 512 validation portraits was **0.16972** in the [−1, 1] training scale. Pairing each prediction with the preceding validation image by rolling the predictions by one gave **0.45423**. A constant pixelwise median computed on 512 training images gave **0.35071**. The comparison confirms that the decoded representation retains image-specific layout and colour. We verified this measurement on CPU and MPS after making the downsampling input contiguous. The panel used a different draw than the close-pair comparison.

## Compare the three continuations at 32k

![Fixed portraits from the 32k control, close-pair and discriminator reconstruction checkpoints](research-figures/matched-32k.png)

All three runs finish at 32,000 updates with matching sample and style RNG states. The 24 validation portraits include one crop with no visible face.

| 32k arm | MMD² | Precision | Coverage | Close hashes | Close in Inception |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched control | 0.03553 | 0.5762 | 0.4473 | 925 | 14,244 |
| Close-pair loss | 0.03316 | 0.5625 | 0.3496 | 936 | 16,770 |
| Discriminator reconstruction | 0.03940 | 0.4609 | 0.3242 | 726 | 13,983 |
| Real validation | | | | 6 | 1,309 |

The close-pair loss reduced clear defects in this panel and produced the lowest MMD². Its 30k reduction in repetition reversed at 32k. The proportion of pairs below the SqueezeNet training cutoff was 16.2%, above the 13.9% control and 6.0% validation rates. The reconstruction decoder's validation MAE improved to 0.16064. Its generator repeated fewer portraits by both distance rules and had worse feature precision and coverage than the matched control.

### Repeat the close-pair comparison on both seeds

![Eight matched portraits from the control and close-pair runs for seeds 28 and 29 at 32k](research-figures/close-pair-two-seeds-32k.png)

Each seed starts from its own single-portrait auxiliary checkpoint at 28k. Within each seed, the saved sample and style random streams match at 32k.

| Seed and arm at 32k | MMD² | Coverage | Close hashes | Close in Inception |
| --- | ---: | ---: | ---: | ---: |
| 28, control | 0.04215 | 0.2969 | 1,045 | 15,164 |
| 28, close-pair loss | 0.04317 | 0.3047 | 1,934 | 18,143 |
| 29, control | 0.03553 | 0.4473 | 925 | 14,244 |
| 29, close-pair loss | 0.03316 | 0.3496 | 936 | 16,770 |
| Real validation | | | 6 | 1,309 |


### The classifier accepts some visibly flawed drawings

![The eight highest scored EMA portraits for each of the three 32k discriminators](research-figures/discriminator-highest-32k.png)

Look at the first portrait in the middle row. It received the highest logit of its group, +2.22, although the mouth and eye line look blurred. The row also repeats a tilted blonde face and a pale green one. High logits give us a way to find cases where the training classifier and visual review disagree.

| 32k arm | Live positives in 512 | EMA positives in 512 | EMA positives with mixed batches in 512 | EMA AUC in separate batches |
| --- | ---: | ---: | ---: | ---: |
| Matched control | 401 | 0 | 23 | 0.99999 |
| Close-pair loss | 476 | 37 | 213 | 0.99770 |
| Discriminator reconstruction | 89 | 0 | 0 | 0.99983 |

Separate batches contain only real or only generated images. Mixed batches contain 16 of each. The main discriminator shares a batch standard deviation channel across portraits, so a portrait can receive a different score when the other images around it change. The close-pair model's separate-batch AUC of 0.99770 means real portraits still ranked higher in almost all real/generated comparisons. Its separate frozen-feature head accepted two of 512 EMA samples. The numerical acceptance rate depends on the classifier, batch composition and generator weights. [Image discriminator scores](research-results/resolution64/study/seed29-matched-32k/discriminator.csv) · [Mixed batches](research-results/resolution64/study/seed29-matched-32k/discriminator-mixed-batches.csv) · [Auxiliary scores](research-results/resolution64/study/seed29-matched-32k/discriminator-projected.csv)

### Exchange the discriminators

![Two heat maps compare every 32k generator with every image discriminator, showing AUC and the number of generated portraits accepted as real](research-figures/cross-discriminators-32k.png)

*Each row is a discriminator and each column is an EMA generator. The dark diagonal shows that a discriminator ranks real validation images above its own generated images. Away from the diagonal, lighter cells approach the chance AUC of 0.50. Each comparison uses the same 512 validation portraits and 512 latent inputs.*

The control discriminator accepts 0 of its own EMA portraits and **496 of 512** from the close-pair checkpoint in separate batches. Its AUC falls from **0.99998 to 0.61045**. In balanced batches, it accepts 507 of the close-pair portraits with AUC 0.46800. Across the six off-diagonal pairs in separate batches, AUC ranges from 0.435 to 0.610, while 443 to 510 generated portraits pass the zero threshold. Both classes receive positive logits frequently away from the diagonal. The three training variants use the same split and common starting point. The classification scores distinguish the particular generator the discriminator has been trained against and generalise poorly across these continuations. [All discriminator/generator pairs](research-results/resolution64/study/seed29-cross-score-32k/cross-discriminator.csv)

### Share one batch context during training

Progressive GANs append a standard deviation channel to encourage variation across generated images. Here the discriminator computes one standard deviation across images for each feature coordinate, averages those numbers, then appends that one scalar to every image in the batch. [Karras et al., *Progressive Growing of GANs*, §3](https://arxiv.org/html/1710.10196#S3)

```text
spread(batch) = mean over feature coordinates of sqrt(variance across images + ε)
logit(image, batch) = image discriminator applied to image features and spread(batch)
```

In a toy example with one feature coordinate, a real-only batch with values `(0, 2)` gives a standard deviation of 1. A generated-only batch with `(1, 1)` gives 0. When all four values share one batch, both classes receive the same value of approximately 0.707. The discriminator can still use image features and condition on the common value. The scalar alone carries no real/fake label inside that balanced batch.

The next matched run resumes the seed 29 control at 32k. The control keeps separate real and generated batches. In the other arm, each group contains 16 real and 16 generated portraits, both for the discriminator update and for the generator's adversarial gradient. The auxiliary SqueezeNet head keeps its original objective. The group size, sample streams, optimiser settings and training split are shared. Lucas et al. also study mixed batches. Their discriminator predicts the fraction of real samples, while this experiment retains individual real/fake scores. [Lucas et al., *Mixed batches and symmetric discriminators for GAN training*, §§3–4](https://proceedings.mlr.press/v80/lucas18a/lucas18a.pdf)

![Eight matched latents generated by the separate-batch control and balanced-batch models at 34k](research-figures/balanced-34k.png)

After 2,000 more updates, balanced batches produce **5** clearly malformed portraits out of 24, compared with **3** for the matched control. Four of the five share the same distorted eye and cheek layout at different latents. MMD² is 0.05497 versus 0.03277, and the close-hash count rises from 902 to 2,387. Compared with its own separate-batch AUC of 0.9941, the balanced discriminator's own mixed-batch AUC stays near 0.9917. Its AUC on the other generator is only 0.3584 in separate batches and 0.4616 in mixed batches. The early test reduces one form of batch dependence and yields worse drawings and repetition in this panel.

![Eight matched latents generated by the separate-batch and balanced-batch models at 36k](research-figures/balanced-36k.png)

At 36k, neither discriminator accepts its own 512 EMA portraits at the zero threshold, in either batch composition. The balanced model's AUC stays at 0.9955 for both batch compositions, while the control moves from 0.9999 to 0.9640. The balanced model's held-out coverage is 0.1836 versus 0.3359, with 1,677 versus 1,118 close hashes. Both have 21 uncertain cases in this panel. The untouched validation group has zero clear defects in its visible faces, six uncertain portraits and one crop without a face. Training draws match between the arms at 36k. The balanced-batch model has a more stable self-classification score across the two contexts and worse portrait metrics at both checkpoints.

## Give a feature head more of the face

A short contour can look plausible on its own. The problem becomes visible when we see the fringe, both eyes and the jaw together. A feature at a deeper layer depends on a larger part of the image. In a 64 px input, the existing SqueezeNet block produces 128 maps of size 15 × 15. A later block yields 256 maps of size 7 × 7. Each later location can see a wider portion of the portrait and still has a position on the grid.

![The four feature scales and frozen cross-channel projections in the original Projected GAN](https://arxiv.org/html/2111.01007v1/ccm.png)

*Figure 2 by Sauer et al. Each scale has its own discriminator and a fixed projection. The authors report that additional layers and feature mixing have distinct effects in their ablation. Our pilot reads two SqueezeNet scales and keeps the original shallow classifier.* [Projected GAN, §3 and Table 1](https://arxiv.org/html/2111.01007#S3)

The **receptive field** is the region of input pixels that can influence one feature location. For kernel size `k`, stride `s` and previous input spacing `j`, one layer changes the maximum field width `r` by the formula below. Padding can reduce the amount of actual image visible at the edges. A Fire module's 1 × 1 route preserves its spatial extent, while its 3 × 3 route enlarges it. The maximum widths computed along the 3 × 3 routes in these blocks are 23 px for the shallow maps and 63 px for the later maps. [Iandola et al., *SqueezeNet*, Fire module in §3](https://arxiv.org/abs/1602.07360)

```text
r_next = r + (k − 1) × j
j_next = j × s
G loss = existing generator loss + 0.25 × mean over generated images of softplus(−layout logit)
```

Both new branches start at the same seed 29 control checkpoint at 32k. Each adds an identical classifier on the 7 × 7 maps, initialised with the same weights. One uses the frozen ImageNet weights in the later SqueezeNet block, and the other uses frozen seeded random weights in the same block. They both keep the pretrained shallow block, the earlier discriminator losses and the same sample streams. The 36k control provides a third reference with the original objective. This tests whether learned filters at the later scale improve the generated faces beyond the effect of adding another classifier. On both CPU and MPS, a two-portrait probe confirmed the map shapes and finite gradients to the input pixels for both projections.

![Matched portraits from the control, random and pretrained deep projection at 34k](research-figures/layout-34k.png)

| Arm at 34k | MMD² | Feature precision | Feature coverage | Close hashes |
| --- | ---: | ---: | ---: | ---: |
| Separate-batch control | 0.03277 | 0.4883 | 0.2617 | 902 |
| Frozen random projection | 0.03746 | 0.4707 | 0.3672 | 936 |
| Frozen pretrained projection | 0.03600 | 0.5215 | 0.4844 | 963 |
| Real validation | | | | 6 |

The pretrained arm covers more real feature neighbourhoods. It also has one additional clear defect in this panel. Latents 215, 299 and 321 result in a clear defect in all three arms. The control loses one visible eye contour, the random projection enlarges the lower face, and the pretrained projection draws a curved artifact across the centre. This gives us a matched failure case to follow at 36k. The added pretrained head accepts three of 512 of its own EMA images, against 20 of 512 for the random head. Their AUCs are 0.9989 and 0.9834, respectively.

![Three rows of matched latents from the original, random and pretrained deep projection runs at 36k](research-figures/layout-36k.png)

| Arm at 36k | MMD² | Feature precision | Feature coverage | Close hashes |
| --- | ---: | ---: | ---: | ---: |
| Separate-batch control | 0.03712 | 0.5879 | 0.3359 | 1,118 |
| Frozen random projection | 0.03632 | 0.5430 | 0.3633 | 1,407 |
| Frozen pretrained projection | 0.03116 | 0.6250 | 0.3789 | 704 |
| Real validation | | | | 6 |

The pretrained projection improves MMD², precision, coverage and repetition at this endpoint. The arms' severe defects occur at different latents, and 21 pretrained portraits still have ambiguous details. The real panel contains one crop without a face and one photo-like portrait, which are reported separately. The control discriminator accepts 355 of 512 EMA portraits from the pretrained generator, with a cross AUC of 0.50094. The pretrained image discriminator and its deeper auxiliary head each accept zero of 512 of their own EMA samples. The image discriminator also accepts only 132 of 512 real validation portraits, which makes the ranking and visual review important alongside its threshold.

### Swap early and late styles

![The same three malformed pretrained portraits with their early or late styles replaced by a cleaner donor](research-figures/style-swap-34k.png)

The three latents with clear defects in all 34k arms are 215, 299 and 321. The two latents rated clear of severe or uncertain defects in all arms are 75 and 103. In each generator, pair each problematic latent with both donors and swap styles after the 16 px stage. Each hybrid keeps the model weights and changes which input supplies either the first six synthesis blocks or the final four. StyleGAN's original style-mixing examples show that early styles often govern pose and face shape. Our test asks where the worst defects in these measured cases follow the recorded styles. [Karras et al., *A Style-Based Generator Architecture for Generative Adversarial Networks*, Figure 3](https://arxiv.org/html/1812.04948#S3.F3)

```text
w_early = mapping(z_early)
w_late = mapping(z_late)
portrait = synthesis(w_early, alternate = w_late, cutoff = 6)
```

| Styles used in the 51 shuffled portraits | Total |
| --- | ---: |
| Original problematic latent at all layers | 9 |
| Problematic early style and coherent late style | 18 |
| Coherent early style and problematic late style | 18 |
| Original coherent donor at all layers | 6 |

The severe defects follow the early style for every selected case across the three checkpoints and both donors. The donors and failures were selected by their 34k ratings, and the same inputs recur across related checkpoints. This makes the result a targeted intervention on those cases. An unfiltered blind grid remains the quality check for random inputs. Reproduce the input pool with `normal((512, 64), 1028, 'cpu')`. Index the pool with the two chosen IDs and call `g(z_early, z_late, cutoff=6)`. The unchanged controls agree with ordinary synthesis within 0.0001 on the [−1, 1] scale. [Shuffled grid](research-results/resolution64/study/seed29-layout-34k/style-swap-blind.png) ·  · [Per-model counts](research-results/resolution64/study/seed29-layout-34k/style-swap-summary.csv)

![Three severe latents followed from 34k to 36k in each of the control, random projection and pretrained projection runs](research-figures/layout-severe-latents.png)

By 36k the large swirl has disappeared from the three pretrained portraits without any style replacement. The eye outlines are still uneven, and the three outputs share a similar pose. The random projection changes its enlarged cheeks into a different repeated head shape. The control continues to produce a distorted face in all three columns.

### Regularise changes in early geometry

Path length regularisation in StyleGAN2 discourages wildly different image changes for similar steps in style space. The new experiment uses an early-layer version of that idea because the style swaps locate the selected severe defects before the 32 px stage. The forward pass gives all layers the same style. We stop the gradient through the late copy of that style when measuring sensitivity, so the measurement concerns changes to the early style with late style fixed. This loss controls the scale of image changes around each style. The visual comparison tells us whether that also improves facial structure. [Karras et al., *Analyzing and Improving the Image Quality of StyleGAN*, §3.2](https://arxiv.org/html/1912.04958#S3.SS2)

```text
y = pixel noise drawn from a standard normal and divided by 64
p = length of the gradient of dot(portrait, y) with respect to the early style
a = running mean of p, updated with weight 0.01
L_path = mean over four latents of (p − a)²
G loss = existing loss + 0.5 × 16 × L_path on every sixteenth update
```

The four latents come from the same training draws as the matched control. Pixel noise has a separate random stream. A probe on both CPU and MPS confirmed finite gradients back to the generator. The new continuation starts from the same 32k seed 29 checkpoint. Evaluate random portraits and the three diagnosed latents without replacing their styles at inference time.

![Eight fixed 34k latents showing the pale and malformed outputs of high-weight early path regularisation](research-figures/coarse-path-34k.png)

At 34k, weight 0.5 gives MMD² **0.10467**, precision **0.0625** and coverage **0.0195**. The matched control reaches **0.03277**, **0.4883** and **0.2617**, respectively. Several portraits become almost white in the fixed-latent grid. Among the first 125 scheduled updates, the median weighted path term is 9.37 and its maximum is 3,501.07, so it can dominate the adversarial objective. We corrected a CSV column-order error and verified the weighted sum against the recorded loss and the saved random streams. The next continuation uses weight 0.005 from the same unregularised 32k starting checkpoint. [34k validation scores](research-results/resolution64/study/seed29-coarse-path-34k/metrics.csv) · [Verified 34k training log](research-results/resolution64/study/seed29-coarse-path-34k/losses-34000-verified.csv)

The high-weight run deteriorates further at 36k, with MMD² **0.17316** and zero precision and coverage at the chosen feature-neighbourhood threshold. Its discriminator ranks all 512 validation portraits above all 512 EMA draws. The lower-weight run is a new continuation from 32k with the matched optimiser and sample streams. [36k validation scores](research-results/resolution64/study/seed29-coarse-path-high-36k/metrics.csv) · [Corrected 36k loss log](research-results/resolution64/study/seed29-coarse-path-high-36k/losses.csv)

At weight **0.005**, the pale collapse goes away. The median weighted path term in the first 2,000 updates drops to 0.094, with an occasional spike as high as 197.19. The added loss still leaves broken eyes and repeated distortions. MMD² changes from 0.03277 to 0.04331. The selected pairs show earlier artifacts taking different forms under the penalty.

![Eight targeted 34k pairs showing malformed eyes under both the control and lower path penalty](research-figures/coarse-path-low-34k.png)

The regularised run reduces the number of close dHash pairs from 1,118 to 681, while MMD² moves from 0.03712 to 0.03844. Its discriminator ranks all its own EMA draws below all real validation draws, but accepts 489 of 512 control EMA draws. When the two classes share batch statistics it still accepts 493 control images, with AUC 0.5942. The six matched failures below show why rejection by a model's own discriminator and reduced repetition are insufficient evidence of better structure.

![The six shared structural failures at 36k, with the control on top and the lower path penalty below](research-figures/coarse-path-low-36k.png)

## Reuse fakes from earlier checkpoints

At 32k the control discriminator treated 496 of 512 outputs from the close-pair generator as real, even though the visual panel included broken eye contours. A discriminator can learn cues that are specific to the generator it sees at training time. Here we give it generated portraits from two earlier training runs so it sees more than one family of imperfections. SimGAN used a buffer of earlier refiner outputs to preserve a useful history of negatives. Our test uses two fixed EMA generators as sources. [Shrivastava et al., *Learning from Simulated and Unsupervised Images through Adversarial Training*, §2.3](https://arxiv.org/html/1612.07828#S2.SS3)

![The SimGAN diagram showing current synthetic outputs and a buffer of earlier outputs feeding the discriminator](https://arxiv.org/html/1612.07828v2/history_illust.png)

*Figure 4 by Shrivastava et al. The discriminator sees both current and earlier refiner outputs. This project uses a fixed pool and keeps the real, current fake and replay groups separate when computing the batch statistic.* [Original figure](https://arxiv.org/html/1612.07828#S2.F4)

Generate 1,024 native 64 px portraits from each of the seed 28 patch checkpoint at 28k and the seed 29 close-pair checkpoint at 32k. The latent seeds are 42017 and 42018. Each update draws one replay source, then samples 32 portraits from it with replacement. Replay sampling uses its own random stream. The continuation starts from the same seed 29 32k control used by the feature-head comparison. The shallow auxiliary classifier and the generator's loss are unchanged.

```text
L_D = mean softplus(−D(real))
    + 0.75 × mean softplus(D(current fake))
    + 0.25 × mean softplus(D(replayed fake))
```

For example, if the two fake terms average 0.2 and 1.4, their weighted sum is `0.75 × 0.2 + 0.25 × 1.4 = 0.5`. The total negative weight stays at one. Stronger rejection of the replay sources would show that the discriminator learned their cues. A separate evaluation with other checkpoint families tests whether that carries over.

![Eight matched anime portraits from the control and history-replay runs at 36k](research-figures/replay-36k.png)

| Arm at 36k | MMD² | Feature precision | Feature coverage | Close hashes |
| --- | ---: | ---: | ---: | ---: |
| Separate-batch control | 0.03712 | 0.5879 | 0.3359 | 1,118 |
| Replay | 0.03301 | 0.6777 | 0.4043 | 1,076 |
| Real validation | | | | 6 |

On a fresh draw of 512 from each replay source, separate-batch AUC increases from 0.9674 to 0.9994 for the patch generator and from 0.6403 to 0.9930 for the close-pair generator. The two rates are close to 1 because the discriminator has seen other samples from both generators during training. The previously unseen pretrained-layout generator gives AUC 0.5499, up from 0.5009, and 194 of 512 portraits pass the zero threshold. The four defects form two recurring patterns at different latents. The distinction between fit to known negative sources and visual quality remains important.

## Give the early layers more room

The style swaps make the 4, 8 and 16 px stages a place to test more generator capacity. StyleGAN2 used a resolution-specific capacity test when the authors found that their highest-resolution layers were making a smaller contribution than expected. They increased capacity in both networks. Here the fault appeared earlier in synthesis, so the experiment adds capacity only to the generator at those three early sizes. The discriminator, training images and sampling settings are shared with the control. [Karras et al., *Analyzing and Improving the Image Quality of StyleGAN*, §4.2](https://arxiv.org/html/1912.04958#S4.SS2)

![Net2Net compares training a new model from scratch with expanding a trained model and continuing it](https://arxiv.org/html/1511.05641v4/net2networkflow.png)

*Figure 1 by Chen, Goodfellow and Shlens. The second row shows the workflow this experiment borrows. The larger model inherits the smaller model's function before learning further.* [Original figure](https://arxiv.org/html/1511.05641#S1.F1)

After the second block at each of 4, 8 and 16 px, a new branch takes the current feature map `x` and style vector `w`. A style-modulated 3 × 3 convolution makes an update, and a 1 × 1 convolution `P` mixes its channels before adding it back to `x`. Start every `P` at zero. For example, if one feature has value 0.6 and the new branch produces 0.4, the outgoing value is initially `0.6 + 0 × 0.4 = 0.6`. Once the projection learns a weight of 0.1 in that example, its contribution becomes 0.04. The branch can gradually change the features that carry pose and facial structure. This uses the function-preserving idea from Net2Net and the zero-initialised residual idea from ReZero, here with a channel projection at each chosen size. [Net2Net, §2.2](https://arxiv.org/html/1511.05641#S2.SS2) · [Bachlechner et al., *ReZero is all you need*](https://proceedings.mlr.press/v161/bachlechner21a.html)

```text
x_new = x + P(R(x, w))
P_initial = 0  ⇒  x_new = x for every x and w
```

The generator goes from 553,827 to 796,003 trainable parameters. At the fork, ordinary and mixed-style outputs matched bit for bit in a CPU probe for both the live generator and its EMA copy. A two-update smoke test produced the same saved weights when run directly and when resumed between updates. Adam keeps the existing history for the inherited parameters and starts a fresh group for the added layers.

Both MPS runs fork from the seed 29 pretrained-layout checkpoint at 36k and train through 40k. Compare random untruncated validation draws at the same update, with the diagnosed 34k cases as a separate targeted check.

```sh
fork=runs/style64-study/filtered-demod-seed29-layout-pretrained-projected-0.25-mix-0.5-from-projected-32000/layout-pretrained-36000.pt
for generator in filtered-demod filtered-early-residual; do
  python -m scripts.run_anime_research --seed 29 --generator "$generator" \
    --resume-from "$fork" --extension 4000 --mix-probability 0.5 \
    --projected-weight 0.25 --layout-head pretrained
done
```

![Eight identical latent inputs at the 36k fork, the 38k control and the 38k expanded generator](research-figures/early-residual-38k.png)

| Run | MMD² | Feature precision | Feature coverage | Close hashes |
| --- | ---: | ---: | ---: | ---: |
| 36k fork | 0.03117 | 0.6250 | 0.3789 | 704 |
| 38k control | 0.03433 | 0.5352 | 0.3613 | 542 |
| 38k early residual | 0.03021 | 0.6348 | 0.4570 | 925 |
| Real validation | | | | 6 |

The expanded generator moves closer to real validation in these feature metrics. It also produces six clear defects versus three in the matched control, with a repeated doubled eye contour. Both discriminators reject all their own EMA samples, while the expanded arm's discriminator accepts 482 of 512 control samples. The 38k result provides another example of why the feature metrics and adversarial scores need visual checks.

![Eight identical latent inputs at the 36k fork, the 40k control and the 40k expanded generator](research-figures/early-residual-40k.png)

| Run | MMD² | Feature precision | Feature coverage | Close hashes |
| --- | ---: | ---: | ---: | ---: |
| 36k fork | 0.03117 | 0.6250 | 0.3789 | 704 |
| 40k control | 0.02548 | 0.5156 | 0.4883 | 816 |
| 40k early residual | 0.02901 | 0.5215 | 0.3984 | 1,112 |
| Real validation | | | | 6 |

At 40k the expanded generator has fewer clear defects than the matched control and more uncertain portraits and repeats. The direction of the visual difference between the two 40k architectures reverses relative to 38k, so these runs offer mixed evidence for adding early capacity. The two continuations have identical saved training and augmentation random streams at both updates. The 40k control discriminator gives the expanded generator a separate-batch AUC of 0.5055 and a mixed-batch AUC of 0.5352.

## Check the deeper head on two seeds

Repeat the 32k fork on seed 28 and compare both seeds at a shared 34k endpoint.

| Run at 34k | MMD² | Feature coverage | Close hashes |
| --- | ---: | ---: | ---: |
| Seed 28 control | 0.03723 | 0.3750 | 1,355 |
| Seed 28 pretrained layout | 0.02917 | 0.4121 | 1,476 |
| Seed 29 control | 0.03277 | 0.2617 | 902 |
| Seed 29 pretrained layout | 0.03600 | 0.4844 | 963 |
| Real validation | | | 6 |

Coverage improves on both seeds, and clear defects increase in both in this panel. The seed 28 pretrained run can have a lower MMD² while producing repeated broken eye outlines. The image discriminators accept zero or one of 512 of their own EMA samples at this point. Their acceptance does not track the visual defect counts. [Metrics](research-results/resolution64/study/seed28-layout-two-seeds-34k/metrics.csv) · [Repetition](research-results/resolution64/study/seed28-layout-two-seeds-34k/repetition.csv) · [Discriminator scores](research-results/resolution64/study/seed28-layout-two-seeds-34k/discriminator.csv)

Both pretrained runs show fewer clear defects than their paired control. The result is stronger on seed 29. Seed 28 also repeats more close hashes and has a slightly higher MMD². The independent random panel earlier in this chapter still found one clear defect in the seed 29 pretrained run.

| Run at 36k | MMD² | Feature coverage | Close hashes |
| --- | ---: | ---: | ---: |
| Seed 28 control | 0.03367 | 0.3555 | 1,120 |
| Seed 28 pretrained layout | 0.03414 | 0.4355 | 1,569 |
| Seed 29 control | 0.03712 | 0.3359 | 1,118 |
| Seed 29 pretrained layout | 0.03116 | 0.3789 | 704 |
| Real validation | | | 6 |

Both control discriminators give their own EMA samples zero positive scores. The seed 28 control discriminator accepts **483 of 512** EMA portraits from the pretrained seed 28 generator, including outputs with clear defects. Its separate-batch AUC against that generator is **0.3744**. In the mixed-batch check it accepts **494 of 512**, with AUC **0.3980**. It ranks these unfamiliar fakes above genuine validation images more often than the reverse. This is evidence that the discriminator can be fooled by another generator and that its score needs an independent visual check. [36k metrics](research-results/resolution64/study/seed28-layout-two-seeds-36k/metrics.csv) · [Repetition](research-results/resolution64/study/seed28-layout-two-seeds-36k/repetition.csv) · [Cross-discriminator scores](research-results/resolution64/study/seed28-layout-two-seeds-36k/cross-discriminator.csv)

![The three structurally malformed seed 28 pretrained portraits at 36k and their positive control-discriminator scores](research-figures/discriminator-false-positives-36k.png)

The three clear failures in that pretrained run all pass the other discriminator's threshold. Their logits range from +4.33 to +4.67 in separate batches. Here a score above zero is its operational real decision. The ratings reveal duplicated contours and misplaced facial detail even at those positive scores. [Scores for the three blind-rated examples](research-results/resolution64/study/seed28-layout-two-seeds-36k/defective-sample-cross-scores.csv)

## Give facial structure its own reference

The next measurement uses 28 points around the eyes, nose, mouth and face outline from a detector trained on drawn anime faces. Its authors describe support for near-frontal faces. A detector can miss profiles, interpret an occlusion incorrectly, or predict a plausible position on a broken image. A held-out landmark error therefore measures agreement with these approximate labels. Visual review still determines whether generated faces look coherent. [H. Takahashi, *Anime Face Detector*](https://github.com/hysts/anime-face-detector) · [Annotation dataset](https://huggingface.co/datasets/nikhilr01/anime-faces-landmarks)

![The anime face detector's published layout of 28 landmark points](https://raw.githubusercontent.com/hysts/anime-face-detector/main/assets/landmarks.jpg)

*Landmark indexing from the detector's author. The eye points provide a local reference for probing the failures in the style swaps.* [Original illustration](https://github.com/hysts/anime-face-detector#anime-face-detector)

The local Kaggle ZIP and the pinned archive used by the annotation provider have the same SHA-256, `b50c3f2e1bbad0d119f8c5748a0d01138cb56152fb8997ce5c8b139129bf3c23`. The provider's loader sorts the 21,551 PNGs directly under its image directory. We sort the outer `data/*.png` members in the same way and join those rows to our existing manifest by ZIP path. The annotation file is pinned to revision `c8a4d6c634ab019e65b574b164662f21c76c643d`. Coverage is 13,473 of 13,647 training rows, 1,660 of 1,697 validation rows and 1,653 of 1,685 test rows using the provider's confidence flag. All original split assignments are preserved. The test counts describe file alignment only. [Mirror archive record](https://huggingface.co/datasets/huggan/anime-faces/tree/67ebcf8c69b45feb3883d695f04227078a6c9da9) · [Provider's loading code](https://github.com/nikhilr612/tinyflow/blob/master/tinyflow/data/animefaces.py) · [Local alignment counts](research-results/resolution64/study/landmark-alignment/landmarks-coverage.csv)

![The detector's eye and face points overlaid on 16 random portraits from the local training split](research-figures/landmark-alignment.png)

For a point coordinate `u` in the provider's image units, `32 × (u + 1)` gives its position on the 64 px grid. For example, `u = −0.25` maps to pixel coordinate 24. A few coordinates extend beyond the image. Preserve them during alignment and omit them from the visible overlay. The annotated portraits above are sampled from the training split with seed 12629. The points align with the eyes and mouths by inspection, including some cases where the detector estimates the position of partly hidden features.

Lo, Cheng and Yu used a related idea in human-to-anime style transfer. They compared landmark positions in an input portrait and its stylised output. Our generator starts from noise, so the geometry reference comes from the training images. The small model in this section measures shape on complete 64 px portraits. It can supply a differentiable score while a separate review assesses drawing quality. [Lo, Cheng and Yu, *Feature Weighted Cycle Generative Adversarial Network*, §2.2](https://www.mdpi.com/2079-9292/13/23/4761)

![The authors' diagram of an input portrait and its anime translation with facial points drawn over both](https://mdpi-res.com/electronics/electronics-13-04761/article_deploy/html/images/electronics-13-04761-g002-550.jpg)

*Figure 2 by Lo, Cheng and Yu. The authors use corresponding points to compare the input and its transformation.* [Original figure](https://www.mdpi.com/2079-9292/13/23/4761)

Three stride-2 convolutions reduce each image to an 8 × 8 feature map. A small regression head predicts the 56 coordinates. It learns with Smooth L1 on 13,473 training portraits that meet the provider's confidence threshold. We evaluate on the corresponding 1,660 validation portraits. A point error is the Euclidean distance between the predicted and detector positions, multiplied by 32 to convert to pixels.

| Validation model | Mean point error | Points at most 4 px away |
| --- | ---: | ---: |
| Predict the same mean training shape for every image | 3.67 px | 66.4% |
| Predict a shape from each image after 8 CPU epochs | 1.76 px | 93.8% |

![Eight validation portraits with original detector landmarks above and the fitted probe's landmarks below](research-figures/landmark-probe-validation.png)

To see whether the model responds to deformation, fit the mean `μ` and covariance `Σ` of its shape predictions on the training portraits. For a generated image, let `q` be its predicted shape. The squared distance accounts for ordinary variation and correlation between points. For example, both eyes shifting together can be common when the head moves. One eye shifting in isolation can be rarer. A small diagonal term stabilises the inverse covariance.

```text
λ = 0.1 × mean of the diagonal of Σ
shape distance² = (q − μ)ᵀ (Σ + λI)⁻¹ (q − μ)
```



```sh
curl --fail --location \
  https://huggingface.co/datasets/nikhilr01/anime-faces-landmarks/resolve/c8a4d6c634ab019e65b574b164662f21c76c643d/landmarks.npz \
  --output data/prepared64/landmarks-source.npz
python -m scripts.fit_anime_landmark_probe --seed 29 --epochs 8
```


## Can the discriminator tell which lines are sharper?

Li et al. trained a GAN on a separate 64 px anime dataset and used edge-blurred training portraits as discriminator negatives. They report fewer visibly distorted outputs in their setup. Their changes also include self-attention, regularisation and memory. The isolated question here is whether our existing score responds to edge blur when the comparison controls which images the discriminator sees together. [Li et al., *BaMSGAN*, §3.2 and §4](https://www.mdpi.com/2227-7390/11/20/4401)

![The paper's original anime portraits and corresponding edge-blurred variants](https://mdpi-res.com/mathematics/mathematics-11-04401/article_deploy/html/images/mathematics-11-04401-g002-550.jpg)

*Figure 2 by Li et al. The colours and pose can stay similar while edge transitions become softer.* [Original figure](https://www.mdpi.com/2227-7390/11/20/4401)

On 512 validation portraits, form a mask `m` from the strongest fifth of each luminance Sobel map. Smooth the mask with a Gaussian of standard deviation 0.6 px. Combine each image `x` with a blurred copy `blur(x)` using the mask. At `m = 0.8`, the output pixel takes 80% of the blurred value and 20% of the original.

```text
x_soft = (1 − m) × x + m × blur(x)
```

![Six validation portraits followed by the same portraits with two strengths of edge blur](research-figures/edge-blur-probe.png)

At blur standard deviation 1.4 px, the four main discriminators distinguish originals from softened copies with separate-batch AUC between **0.965** and **0.980**. When the copies share the same 16-original and 16-softened batch context, the AUCs drop to **0.459–0.562**. The models can use the shared batch standard deviation as a clue when all the blurry images are together. Comparing the original and softened copy under one shared context weakens that clue. The two single-image layout heads from 36k reach **0.665** and **0.724** on the same stronger blur. [Paired blur evaluation](research-results/resolution64/study/edge-blur-probe/discriminator-edge-blur.csv)

One follow-up adds a ranking term to the layout head, which scores one image at a time. It compares an original training portrait with its softened copy. For training, the mask uses a 3 × 3 box average and the blur uses the separable 5-tap kernel `[1,4,6,4,1] / 16`. This keeps the transform on the training device. The other losses and the shared 36k starting checkpoint match the 40k control.

```text
L_edge = mean softplus(s_layout(x_soft) − s_layout(x))
L_layout_D = L_layout_D_original + 0.25 × L_edge
```

If the original scores 2 and its softened copy scores 0.5, the added term before weighting is `softplus(−1.5) ≈ 0.20`. Swapping the two scores raises it to about 1.70. A two-update MPS test checked the image transform, checkpoint resume, and loss log. The full training continuation starts from the seed 29 pretrained 36k fork. Its visual and cross-discriminator comparison will determine whether training this preference improves generated linework.

```sh
fork=runs/style64-study/filtered-demod-seed29-layout-pretrained-projected-0.25-mix-0.5-from-projected-32000/layout-pretrained-36000.pt
python -m scripts.run_anime_research --seed 29 --generator filtered-demod \
  --resume-from "$fork" --extension 4000 --mix-probability 0.5 \
  --projected-weight 0.25 --layout-head pretrained --edge-rank-weight 0.25
```

![Matched random inputs at 38k with the control and the edge-ranking continuation](research-figures/edge-rank-38k.png)

At 38k, check the single-image layout head on 512 originals and their softened copies. Both copies come from validation images. The new head puts the original first in **98.0%** of pairs, up from **81.3%** for the control. The AUC grows from **0.642** to **0.836**. This verifies that the loss changes the intended preference. Its effect on generated portraits is mixed. Close hashes increase from 542 to 677. The new outputs can still omit one eye or draw an extra line across the cheek.

The average luminance power above or equal to 0.25 cycles per pixel is **10.53%** for the control and **10.54%** for the edge-ranked generator, against **10.07%** for real validation. This aggregate can include haloing and repeated lines. Here it gives little evidence that the improved preference of the head translates to more sharp detail in the generated set. [Frequency measurements](research-results/resolution64/study/seed29-edge-rank-38k/luminance-spectra.csv)

![The control, larger generator and edge-ranking arm at 40k for eight shared random inputs](research-figures/edge-rank-40k.png)

The 40k layout head gives the original a higher score in **511 of 512** validation pairs, versus **380 of 512** for the control head. The ranking arm has 651 close hash pairs versus 816 for the control, while MMD² worsens from 0.02548 to 0.03844 and coverage falls from 0.4883 to 0.2793. Some defects survive all three versions on the same inputs. Earlier panels gave different defect counts at 40k, so a single sample of 24 gives an incomplete view of relative quality.

The edge-ranked run's image discriminator accepts zero of 512 of its own EMA samples when each class is in a separate batch. It accepts 511 of 512 when the samples come from the larger generator. The latter AUC is **0.260** in separate batches and **0.340** in mixed batches. Training a head to detect soft lines leaves the image discriminator's transfer problem visible. [40k cross-discriminator scores](research-results/resolution64/study/seed29-edge-rank-40k/cross-discriminator.csv)

## Change the geometry at a fixed latent

Pix2pix studies how pairing an input with an output changes adversarial image translation. SPADE separates what goes where from the appearance in its Figure 1. In our pilot, a single latent supplies the style, and three shapes supply different positions for the eyes and jaw. The targets come from the validation split at the 20th, 50th and 80th percentiles of horizontal eye centre among high-confidence annotations. We keep the same eight latent draws for all three shapes. [Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks*, §3](https://arxiv.org/html/1611.07004#S3) · [Park et al., *Semantic Image Synthesis with Spatially-Adaptive Normalization*, Figure 1](https://arxiv.org/html/1903.07291#S0.F1)

![The SPADE authors show different semantic layout inputs across columns and style references down rows](https://arxiv.org/html/1903.07291v2/teaser.png)

*Figure 1 by Park et al. Changing a column changes the layout. Changing a row changes the reference style. This is an example of testing each input separately.* [Original figure](https://arxiv.org/html/1903.07291)

The pilot freezes the 36k generator and the landmark probe `P`. The original shape reference is a set of 28 points `p`. Change only the first six layers' style, starting at the mapped style `w₀`. The later 32 and 64 px layers keep `w₀`. Scale each optimisation parameter by the standard deviation of that style dimension over 2,048 random latents. For example, a dimension with standard deviation 0.4 and a learned offset of 0.5 changes its style coordinate by 0.2.

```text
w_early = w₀ + σ_w × δ
x(δ) = G(w_early, w_late = w₀)
L(δ) = mean((P(x(δ)) − p)²) + 0.003 × mean(δ²)
```

After 80 updates of `δ`, the mean point error according to the fitted probe drops from **4.70 px** to **2.54 px**. Compare each output with the next target in the cycle. Sixteen out of 24 outputs are closer to the assigned target than the swapped one. The target at validation row 367 fares worse under this check, with **2.36 px** to the requested target and **2.23 px** to the alternative. The grid shows some coherent shifts in eye direction and head tilt, along with melted contours in cases such as latent 1. The same probe supplies the gradient and the reported point error, so this is a test of steerability under one measurement. Tag visible eye occlusion separately because a detector may infer a location under bangs or glasses. [Per-portrait target errors](research-results/resolution64/study/geometry-control-layout-pretrained-36000-seed60451-80steps/paired-errors.csv)

An otherwise identical 20-step run reaches **3.21 px** and puts **13 of 24** outputs closer to the requested shape than the swapped one. Two of the three target groups are closer on average to the alternative at 20 steps. The stronger steering at 80 steps still leaves ambiguity between adjacent shapes and visibly changes some textures. [20-step errors](research-results/resolution64/study/geometry-control-layout-pretrained-36000-seed60451-20steps/paired-errors.csv) · [20-step grid](research-results/resolution64/study/geometry-control-layout-pretrained-36000-seed60451-20steps/geometry-steering.png)

Repeat the 80-step pilot with eight new latent inputs, seed 60452. Evaluate the resulting portraits with the original HRNetV2 estimator, which did not supply optimisation gradients. The same fixed face box is used for all 64 px crops. All 24 original and generated pairs clear the 0.3 landmark-confidence threshold. The external estimate of point error drops from **5.24 px** to **3.57 px**. Seventeen of 24 outputs are closer to the requested shape than the swapped one. Both estimators still share the detector's notion of landmark placement because the small probe learned from its labels. The figure includes cases where the desired eye positions shift and the physical drawing still looks wrong. [HRNetV2 weights](https://huggingface.co/hysts/anime-face-detector-hrnetv2/tree/9b3435248b26aeb82e2a8578fe9d86d5d57158af) · [External scores](research-results/resolution64/study/geometry-control-layout-pretrained-36000-seed60452-80steps/hrnet-errors.csv)

![A repeat with eight new latents that were also measured by the original HRNetV2 estimator](research-figures/geometry-steering-repeat.png)

![Each column keeps one original latent and changes only the requested face geometry in the three lower rows](research-figures/geometry-steering-80.png)

```sh
fork=runs/style64-study/filtered-demod-seed29-layout-pretrained-projected-0.25-mix-0.5-from-projected-32000/layout-pretrained-36000.pt
probe=outputs/resolution64/study/landmark-probe-seed29-8epochs/probe.pt
python -m scripts.probe_anime_geometry_control "$fork" --probe "$probe" --steps 80 --seed 60451
```

## Train with an explicit geometry input

The next matched continuation gives the generator 28 points as an additional input. An encoder turns the 56 coordinate values into an offset for the styles used at 4, 8 and 16 px. Its last weight matrix starts at zero. The 32 and 64 px layers continue to use the original styles. The real batch supplies a draw from the training distribution of face shapes. Rows below the annotation confidence cutoff still contribute to the adversarial updates and are skipped in the geometry loss. The control starts from the same pretrained 36k state and receives the same images, random latents and style-mixing draws.

```text
w_early = mapping(z) + encoder(p)
w_late = mapping(z)
L_G = L_G_original + 5 × mean SmoothL1(P(G(z, p)), p)
```

Here `p` is a requested geometry and `P` is the frozen landmark probe. The same `p` is added to both early styles when style mixing places a cut before 16 px. The geometry coefficient is an exploratory choice and the probe remains fixed throughout training. At the fork, an MPS check found identical output tensors for matched latent inputs with and without style mixing. A two-update check successfully saved and resumed the new encoder and its optimiser group.

The evaluation uses the same 512 latent draws as the other arms and a saved, independently seeded draw of shape conditions from the training split. A separate fixed-latent panel switches among the three held-out geometry targets used above. Check visible geometry on that panel and compare clear defects and repetition on a blind random sample. Scores from the training probe can show whether the model uses the condition according to its own loss. Independent predictions and a visual comparison can test whether the intended shape actually appears.

```sh
fork=runs/style64-study/filtered-demod-seed29-layout-pretrained-projected-0.25-mix-0.5-from-projected-32000/layout-pretrained-36000.pt
probe=outputs/resolution64/study/landmark-probe-seed29-8epochs/probe.pt
python -m scripts.run_anime_research --seed 29 --generator filtered-geometry \
  --resume-from "$fork" --extension 4000 --mix-probability 0.5 \
  --projected-weight 0.25 --layout-head pretrained --geometry-probe "$probe" --geometry-weight 5
```

![Control and geometry-conditioned samples from eight matched latent inputs at 38k](research-figures/geometry-conditioned-38k.png)

MMD² moves from **0.03433** to **0.02908** and coverage from **0.3613** to **0.4414**. The close-hash count rises from 542 to 580. The own-model discriminator accepts zero of its 512 EMA samples and accepts 510 of 512 from the control generator.

Now reuse the hold-out shapes and vary only the condition. With coefficient 5, outputs in the same column change little. The original HRNetV2 gives **4.82 px** error against the requested targets and **4.81 px** against the swapped ones. It favours the requested target in 11 of 24 cases. The weaker result is about control over geometry. The decrease in visual failures in the random panel does not yet explain what caused that change. A second continuation tests coefficient 25 from the same 36k fork. [Condition-change scores](research-results/resolution64/study/geometry-control-geometry-38000-seed60452-0steps/hrnet-errors.csv)

![The conditioned model at 38k, where changing the target shape produces small visible differences](research-figures/geometry-conditioned-targets-38k.png)

For the fixed-latent check, pass a conditioned checkpoint to `scripts.probe_anime_geometry_control` with `--steps 0`. It writes `portraits.npz` with the generated crops and the target coordinates. To evaluate that file independently, install `anime-face-detector==0.1.0` and pass the pinned HRNetV2 weights to `python -m scripts.check_anime_landmarks_external PATH_TO_PORTRAITS --weights PATH_TO_WEIGHTS`.

![Control and geometry-conditioned samples at 40k on eight shared latent inputs](research-figures/geometry-conditioned-40k.png)

For the same latent indices at 40k, the weight-5 arm has **2 clear defects**, **13 uncertain portraits** and **9 clear portraits** out of 24. The control has **7 clear defects**, **9 uncertain portraits** and **8 clear portraits**. The variant also reduces close hash pairs from 816 to 554. MMD² worsens from **0.02548** to **0.03203** and coverage from **0.4883** to **0.4375**. This is a repeated visual benefit for one training seed. Much of the shift is from clearly broken to uncertain. The fixed-latent target change again gives similar HRNetV2 errors to requested and swapped shapes, **5.342 px** and **5.347 px**.

With weight 25 at 38k, the original HRNetV2 estimator gives **4.905 px** mean point error to the requested target and **4.905 px** to the swapped target. Thirteen of 24 portraits are closer to the assigned shape. Its matched control gives **3 clear defects and 10 uncertain portraits**. The close-hash count increases from 542 to 856 and MMD² from 0.03433 to 0.03842. Increasing the coefficient in this range gives little evidence of controllable geometry. The fixed-latent pilot produced stronger shifts through direct optimisation. [Weight-25 target-change test](research-results/resolution64/study/geometry-control-geometry-38000-seed60452-0steps-weight25/hrnet-errors.csv) ·  · [Weight-25 metrics](research-results/resolution64/study/seed29-geometry-weight25-38k/metrics.csv)

![The same eight latent inputs with the control and the stronger coordinate loss at 38k](research-figures/geometry-weight25-38k.png)

On seed 28 at 38k, the weight-5 arm has **6 clear defects**, **11 uncertain portraits** and **7 clear portraits** out of 24. The matched control has **2 clear defects**, **8 uncertain portraits** and **14 clear portraits**. Coverage falls from **0.4453** to **0.3184**, and the count of close hashes drops from 1,169 to 1,038. The visual improvement at seed 29 does not carry to seed 28. In the target-change test, HRNetV2 reports **4.968 px** error for the requested target and **4.980 px** for the swapped one, with 11 of 24 closer to the requested shape. The training and augmentation streams match within the seed 28 pair.

![Seed 28 control and global geometry-conditioned arm on eight equal latent inputs](research-figures/geometry-conditioned-seed28-38k.png)

## Put the condition on a spatial grid

The global style offset gives the generator 56 coordinate values through one vector. It can learn a nearly constant offset while losing the signal about where each point belongs. SPADE puts label information at spatial locations in the generator. Here a simpler continuation draws a separate Gaussian at each of 28 coordinates on a 16 × 16 grid and projects those channels into the generator's 16 px features. Each Gaussian has a width of two native 64 px pixels when measured as its standard deviation. The projection starts at zero, and the loss coefficient stays at 5 for comparison with the coordinate-vector run. [Park et al., *Semantic Image Synthesis with Spatially-Adaptive Normalization*, §3](https://arxiv.org/html/1903.07291#S3)

```text
heatmap_j(u) = exp(−‖u − p_j‖² / (2σ²))
σ = 0.0625 in the normalised image coordinates
x_16_updated = x_16 + Conv_1×1(heatmaps)
```

At the centre `u = p_j`, the Gaussian is one. One standard deviation away it is about 0.61. The small MPS check reproduced the original outputs at initialisation and resumed the updated projection from a saved checkpoint. The next matched run trains this input for 2,000 updates from the same seed 29 36k state.

![Three held-out geometry targets, shown as their original portraits and as 16 px landmark heatmaps](research-figures/landmark-heatmaps-16px.png)

```sh
fork=runs/style64-study/filtered-demod-seed29-layout-pretrained-projected-0.25-mix-0.5-from-projected-32000/layout-pretrained-36000.pt
probe=outputs/resolution64/study/landmark-probe-seed29-8epochs/probe.pt
python -m scripts.run_anime_research --seed 29 --generator filtered-spatial \
  --resume-from "$fork" --extension 2000 --mix-probability 0.5 \
  --projected-weight 0.25 --layout-head pretrained --geometry-probe "$probe" --geometry-weight 5
```

![The same eight latents at 38k in the control, global geometry and spatial geometry runs](research-figures/spatial-geometry-38k.png)

The matched control has **5 clear defects and 8 uncertain portraits** and the global geometry arm has **3 clear defects and 10 uncertain portraits**. The spatial arm also gives 1,051 close hash pairs, compared with 542 for the control. Its MMD² is **0.03687** and coverage is **0.2715**, against **0.03433** and **0.3613** for the control. The external HRNetV2 test gives **4.809 px** mean error for the requested shape and **4.813 px** for the swapped shape. Eleven of 24 outputs are closer to the requested one. This continuation keeps the original random streams and the same 512 geometry conditions as the vector-based model.

A further 2,000-update continuation tests whether the initial reduction in obvious failures persists while diversity and target control improve. Use the previous `spatial-geometry-38000.pt` as the fork with the same probe, settings and weight. The 40k control and vector-based geometry runs provide the matched references.

![The first eight shared latent draws after 40k updates, shown in the control, vector and heatmap arms](research-figures/spatial-geometry-40k.png)

At 40k I mixed 24 validation portraits with 24 draws from each generator, hid their labels and scored the visible structure. The three generators share the same 24 latent indices. The real portraits give the rubric a reference point. All 96 judgements were recorded before I opened the key. The count of uncertain drawings matters because a less obvious defect can still leave a face unconvincing.

| Source | MMD² | Coverage | Close hash pairs |
| --- | ---: | ---: | ---: |
| Real validation | | | 6 |
| Control | 0.02548 | 0.4883 | 816 |
| Coordinate vector | 0.03203 | 0.4375 | 554 |
| Spatial heatmaps | 0.03593 | 0.3926 | 727 |

The spatial model's preliminary advantage at 38k disappears in this panel. In a separate test, eight fixed latents each received three held-out shapes. HRNetV2 measured **4.905 px** mean error to the assigned target and **4.912 px** to the swapped target. Only 10 of 24 portraits were closer to the assigned shape. All 24 passed the confidence cutoff. Holding the latent fixed makes the question concrete. Moving the requested eyes and mouth has little effect on the drawn features. [512-draw metrics](research-results/resolution64/study/seed29-spatial-geometry-40k/metrics.csv) · [Repetition](research-results/resolution64/study/seed29-spatial-geometry-40k/repetition.csv) · [Target changes](research-results/resolution64/study/geometry-control-spatial-geometry-40000-seed60452-0steps/hrnet-errors.csv)

The spatial discriminator accepted **0 of 512** images from its own averaged generator, **483 of 512** from the matched control and **459 of 512** real validation portraits. All three groups used homogeneous batches of 32. Its verdict depends strongly on the source. These numbers raise a further question. Could the *same* drawing receive a different verdict if we changed only the other images in its batch? [Cross-discriminator scores](research-results/resolution64/study/seed29-spatial-geometry-40k/cross-discriminator.csv)

## Can the neighbours change the verdict?

Picture one portrait beside 31 others. Our discriminator measures variation across the 32 feature maps and appends the resulting number to every image. Karras et al. introduced this minibatch standard deviation to help a GAN learn variation. It also opens a path for the neighbours to affect the verdict on our portrait. The following experiment isolates that path. [Karras et al., *Progressive Growing of GANs*, §3](https://research.nvidia.com/sites/default/files/pubs/2017-10_Progressive-Growing-of/karras2018iclr-paper.pdf#page=3)

```text
s(B) = mean over channels and positions of √(variance over portraits + 10⁻⁸)
D(x, B) = classifier(features(x), s(B))
```

A feature with values 1 and 3 in a two-image batch has a population standard deviation of 1. Replace the neighbour's value of 3 with 1. The first portrait stays unchanged, while the standard deviation falls to zero before the numerical offset. A fixed channel gives the classifier the same number for every portrait. Its score can then depend only on the portrait's own features.

I calibrated this constant on 32 batches of 32 real training images from the 36k fork, using a separate random stream. The result was **0.239753**. The new arm keeps the control's weights, optimiser states, images, latents and style-mixing draws. The score can still change as the discriminator learns. The comparison tests whether removing the batch cue helps individual judgements and whether it costs the generator variety.

```sh
fork=runs/style64-study/filtered-demod-seed29-layout-pretrained-projected-0.25-mix-0.5-from-projected-32000/layout-pretrained-36000.pt
python -m scripts.run_anime_research --seed 29 --generator filtered-demod \
  --resume-from "$fork" --extension 4000 --mix-probability .5 \
  --projected-weight .25 --layout-head pretrained --fixed-batch-spread
```

Now hold each portrait's pixels fixed. Give it 31 companions from a separate pool of validation drawings and then replace all 31 with generated companions. Repeat for **512 real anchors and 512 generated anchors**. The generated anchors and companions come from separate latent draws of the seed 28 control at 36k. Both judges below trained with seed 29. Each anchor uses the same 31 indices in the two disjoint pools. This tests sensitivity to a change in batch composition, including an independent generator.

![Each portrait’s score with real companions on the horizontal axis and generated companions on the vertical axis](research-figures/batch-context-38k.png)

Read the left plot by picking one dot. Dots in the lower-right quadrant represent an identical portrait classified as real in one batch and generated in the other. The control at 38k changed its verdict for **150/512 real** and **70/512 generated** anchors. The fixed-channel arm returned identical scores for every anchor in the two contexts. That invariance follows from its construction. It still accepted **347/512** pictures from the matched control and **0/512** from its own averaged generator in the cross-generator comparison. Removing the batch shortcut leaves other ways to recognise a generator. [All paired scores](research-results/resolution64/study/seed29-fixed-spread-38k-context/scores.csv) · [Context summary](research-results/resolution64/study/seed29-fixed-spread-38k-context/summary.csv) · [Cross-generator scores](research-results/resolution64/study/seed29-fixed-spread-38k/cross-discriminator.csv)

![Eight generated portraits with two scores printed under each](research-figures/batch-companions-faces-38k.png)

*Draw 351 moves from +0.09 to −5.98. The pixels above those two numbers are identical. The four examples on the left had the largest score shifts among changed verdicts. The four on the right had the largest shifts among unchanged verdicts. Similar faces in columns five through seven come from distinct latent inputs.*

The matched control had **4 major, 17 uncertain and 3 clear**. All 24 real references were rated clear in this panel. The extra uncertain portraits replaced clear failures. Close hash pairs rose from 542 to **1,339** and mean feature-space pair distance fell from 0.233 to **0.196**. This cost in variety matters even when a fixed grid happens to look tidy. The two checkpoints have identical saved data, latent and style-mixing random streams.  · [Repetition](research-results/resolution64/study/seed29-fixed-spread-38k/repetition.csv) · [Distribution metrics](research-results/resolution64/study/seed29-fixed-spread-38k/metrics.csv)

```sh
study=runs/style64-study
source="$study/filtered-demod-seed28-layout-pretrained-projected-0.25-mix-0.5-from-projected-32000/layout-pretrained-36000.pt"
control="$study/filtered-demod-seed29-layout-pretrained-projected-0.25-mix-0.5-from-layout-pretrained-36000/layout-pretrained-38000.pt"
fixed="$study/filtered-demod-seed29-layout-pretrained-fixed-spread-projected-0.25-mix-0.5-from-layout-pretrained-36000/fixed-spread-38000.pt"
python -m scripts.probe_discriminator_context --source "$source" --out outputs/context-repeat "$control" "$fixed"
```

At 40k the control changed its verdict on **170 real and 85 generated anchors** when the companions changed. The fixed-channel arm again changed zero verdicts, yet it accepted 438 of 512 samples from the control generator. A fresh colour panel gave the fixed arm 2 clear, 22 uncertain and 0 major defects, against 7 clear, 15 uncertain and 2 major for the control. Close hash pairs increased from 816 to 1,555 and coverage fell from 0.4883 to 0.3223. Removing batch dependence makes scores easier to interpret, while the drawings still repeat and many remain ambiguous. [40k context test](research-results/resolution64/study/seed29-fixed-spread-40k-context/summary.csv) ·  · [Repetition](research-results/resolution64/study/seed29-fixed-spread-40k/repetition.csv) · [Cross-generator scores](research-results/resolution64/study/seed29-fixed-spread-40k/cross-discriminator.csv)

## Can the outlines carry the drawing?

Another way to limit shortcuts is to show the discriminator slightly different views during training. On the unaugmented 38k control, 49% of sampled training portraits and 24% of sampled validation portraits scored as real. I kept its 36k starting checkpoint and applied small differentiable transforms to **all three critics**. Each real and generated batch receives an independent draw from the same policy. On the generator update, gradients pass through the transformed view. At inference, the generator emits its usual 64 px drawing. [Zhao et al., *Differentiable Augmentation for Data-Efficient GAN Training*](https://proceedings.neurips.cc/paper/2020/hash/55479c55ebd1efd3ff125f1337100388-Abstract.html) · [Unaugmented score distribution](research-results/resolution64/study/seed29-fixed-spread-38k/discriminator.csv)

Our policy starts at probability 0.20. When enabled, it shifts the portrait by up to two pixels on either axis, reflects the borders and flips it horizontally with probability 0.5. Every four updates we measure the mean sign of the main discriminator on the 128 real images in those updates. An average sign of 0.6 corresponds to 80% positive scores when no scores equal zero. The targeted probability moves by 0.000256 per interval. A separate generator of random numbers keeps the original data and style draws aligned with the control. A five-update MPS replay, interrupted after update three, restored the exact network weights, controller state and random streams. [Karras et al., *Training Generative Adversarial Networks with Limited Data*, §3 and Figure 5](https://arxiv.org/html/2006.06676v2#S3.F5) · [Authors’ controller implementation](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/main/training/training_loop.py)

```text
r = mean sign(D(augmented real images))
p_next = clip(p + sign(r − 0.6) × 128 / 500000, 0, 1)
```

Follow [Figure 2 of the paper](https://arxiv.org/html/2006.06676v2#S2.F2) from generator to discriminator. The transformation sits between them. The generator receives feedback for the view that the discriminator judged. Our experiment uses a smaller set of transforms and includes the two auxiliary classifiers. The original work studies a broader augmentation pipeline.

The contour comparison takes colour away. A fixed gradient filter measures local changes in luminance at a width of 0.8 px. Dark strokes in the resulting diagram mark stronger changes. All panels use one display scale, calibrated on 512 training drawings. Adjacent A/B drawings share the same input, and their left/right ordering is randomised for each pair. A draw counts as a preference when the boundaries around visible eyes, mouth or jaw are easier to follow. Record a tie when the maps are equally legible or both ambiguous. This is a test of the outlines that survive the filter. Colour-only edges and legitimate pose asymmetries limit what it can tell us.

```sh
python -m scripts.run_anime_research --seed 29 --generator filtered-demod \
  --resume-from "$fork" --extension 4000 --mix-probability .5 \
  --projected-weight .25 --layout-head pretrained --adaptive-augmentation
```

### When the pixels match and the training signal changes

The first adaptive run failed. At 38k, 75,842 of 130,816 generated pairs had nearly identical perceptual hashes. The control had 542 such pairs. Its adaptive counterpart accepted all 512 real validation images and all 512 control samples, while rejecting every sample from its own averaged generator. The outlines below show why. One side of each pair keeps returning to the same tangled shape.  · [Randomisation key](research-results/resolution64/study/seed29-adaptive-38k-lines/line-key.csv) · [Repetition](research-results/resolution64/study/seed29-adaptive-augment-38k/repetition.csv) · [Discriminator scores](research-results/resolution64/study/seed29-adaptive-augment-38k/cross-discriminator.csv)

![Eight blinded contour comparisons from the original augmentation experiment, with many repeated shapes on one side](research-figures/augmentation-lines-legacy-38k.png)

*Each pair shares a latent draw. The side carrying the control changes between pairs. This page shows the first eight of the 32 comparisons, in their original random order.*

How can a mild translation produce such a large failure? First ask the code to do absolutely nothing. Set the transform probability to zero and compare its output against an explicit slice-and-stack reference. On this Mac, every RGB value matched. Yet on Apple MPS the gradient of the adversarial loss with respect to the first generator convolution differed by **65.4% in relative L2 norm**. A gradient is the training instruction that tells a weight which way to move. Two implementations can return identical images on the forward pass yet deliver different instructions on the backward pass.

```text
relative gradient error = ‖g_view − g_reference‖₂ / ‖g_reference‖₂
```

The original transform rearranges dimensions after gathering shifted pixels. This creates a valid NCHW-shaped tensor whose values have a different order in memory. Calling `.contiguous()` after the rearrangement brings the storage order into line with the reference. The test below uses eight fixed latents, the actual three critic losses and the same weights on each device. The reported differences are **within** each device. The check identifies a reproducible layout-sensitive backward path in this PyTorch 2.9.1 configuration. It does not isolate which backend kernel causes it. [Full measured gradients](research-results/resolution64/study/augmentation-checks/gradient-parity.csv)

| Gradient at zero augmentation on MPS | Original view, relative error | Contiguous view, relative error |
| --- | ---: | ---: |
| Generated pixels | 0.481 | 0 |
| First mapping weight | 0.524 | 0 |
| First generator convolution | 0.654 | 0 |
| RGB output weight | 0.180 | 0 |

The contiguous implementation also matched the slicing reference at p = 0.20 and p = 1.00 on both CPU and MPS for every gradient inspected. The repeat starts from the original 36k fork and changes only the tensor layout. To reproduce the failed configuration, append `--legacy-augmentation-layout` to the adaptive training command. The corrected arm uses the command as written. The earlier compact fixed-augmentation research run used the original view as well. Its measured images remain evidence about that implementation.

```sh
python -m scripts.check_augmentation_gradients "$fork" \
  --out outputs/resolution64/study/augmentation-checks/gradient-parity.csv
```

![Control, original view and corrected view on eight identical latent draws after 1,000 continuation updates](research-figures/augmentation-layout-37k.png)

Read one column from top to bottom. After 1,000 updates, the control still draws anime portraits. The original view repeats a severely distorted, high-contrast pattern. The corrected view again produces recognisable eyes and faces across these eight inputs. The change is visible within one training seed. Several eyelids and mouths in the bottom row remain indistinct. These first eight training-preview draws establish recovery from collapse on that grid. A blinded, unselected comparison against the ordinary control addresses the harder question of drawing quality.

![Unaugmented control and the corrected augmentation model on the first eight evaluation latents at 38k](research-figures/augmentation-corrected-38k.png)

At 38k, correcting the tensor layout reduced the close-hash count from **75,842 to 993** across the same 512 latent draws. The unaugmented control had **542**, so repetition remains elevated. MMD² was **0.03087** for corrected augmentation, **0.03433** for the control and **0.27470** for the failed implementation. Coverage was 0.4570, 0.3613 and 0.0020, respectively. The corrected and original adaptive checkpoints have exactly matching data/latent, style-mixing and augmentation random states. Their controller probabilities diverged to 0.273 and 0.328 as their discriminators learned different responses. [Corrected metrics](research-results/resolution64/study/seed29-adaptive-corrected-38k/metrics.csv) · [Corrected repetition](research-results/resolution64/study/seed29-adaptive-corrected-38k/repetition.csv) · [Original metrics](research-results/resolution64/study/seed29-adaptive-augment-38k/metrics.csv)

In a fresh blind colour panel, the corrected arm had **4 clear, 18 uncertain and 2 major defects** out of 24, against **2 clear, 20 uncertain and 2 major** for the control. The real group had 21 clear, 2 uncertain and one clothing crop without a visible face. The repair recovers usable training. A consistent advantage over ordinary training in the shape of eyes or mouths remains unproven.  ·  · [A/B key](research-results/resolution64/study/seed29-corrected-38k-lines/line-key.csv)

![First eight blinded outline pairs for corrected augmentation versus the ordinary control](research-figures/augmentation-lines-corrected-38k.png)

*In pair 4 both drawings contain eyes and a jaw, while the mouth is easier to locate on side B. In pair 3 both maps have large, partially empty eye outlines. A tie preserves that uncertainty.*

The corrected discriminator classified **399/512** control drawings and **350/512** real validation portraits as real in separate batches. It classified **0/512** images from its own averaged generator as real. Switching generator still fools it, even after fixing the backward path. [Cross-generator scores](research-results/resolution64/study/seed29-adaptive-corrected-38k/cross-discriminator.csv)

There is also a geometry check that requires no guessed target for a generated face. Estimate 28 landmarks, mirror the portrait and its crop box, estimate again, then reflect the coordinates back and exchange left/right landmark identities. HRNetV2's built-in flip averaging is disabled on both passes so it cannot enforce agreement for us. Across all 512 drawings per group, the mean discrepancy was **1.035 px** on real validation portraits, **1.076 px** on the control and **25.906 px** on the collapsed arm at 38k. All predictions contribute, including low-confidence ones. The collapsed arm's mean confidence was only 0.189, compared with 0.853 for the control. Equivariance measures consistency of the detector on the drawing. A plausible but consistently misplaced point can still score well. [Per-image flip results](research-results/resolution64/study/seed29-adaptive-38k-lines/flip-consistency.csv)

### Does corrected augmentation help across seeds?

The repaired 38k model's landmark estimates moved **0.956 px** on average under the flip check, with mean confidence 0.860. Its geometry is far more stable under this transformation than the collapsed model's. To see whether that translates into good drawings, compare fresh panels from two training seeds. [Corrected flip measurements](research-results/resolution64/study/seed29-corrected-38k-lines/flip-consistency.csv)

![Matched latent draws at 40k, seed 29, with the corrected augmentation arm in the second row](research-figures/augmentation-corrected-40k.png)

| Seed and training step | Arm | MMD² ↓ | Coverage ↑ | Close pairs ↓ |
| --- | --- | ---: | ---: | ---: |
| 29 at 40k | Control | 0.02548 | 0.4883 | 816 |
| 29 at 40k | Corrected augmentation | 0.03389 | 0.4512 | 858 |
| 28 at 38k | Control | 0.03090 | 0.4453 | 1,169 |
| 28 at 38k | Corrected augmentation | 0.03514 | 0.4531 | 1,306 |

MMD² compares distributions of image features. Coverage asks how many reference neighbourhoods contain a generated example. A close pair has at most three differences in a 64-bit image hash. There are 130,816 distinct pairs among 512 images, including six close pairs in the validation sample. Blind categories describe the visible facial structure. An uncertain drawing may have a plausible fringe hiding an eye or a stroke that is hard to interpret at native resolution. [Seed 29 metrics](research-results/resolution64/study/seed29-adaptive-corrected-40k/metrics.csv) ·  · [Seed 28 metrics](research-results/resolution64/study/seed28-adaptive-corrected-38k/metrics.csv)

![The same comparison for seed 28 at 38k](research-figures/augmentation-corrected-seed28-38k.png)

The eye and mouth outlines still vary in quality. On the second seed, the adaptive discriminator accepted **491/512** control drawings and **490/512** real portraits, yet accepted only **1/512** of its own averaged generator's drawings. At 40k on seed 29 the corresponding counts were 311, 440 and zero. Each rate here uses separate batches and a positive logit as the decision rule. The repaired implementation stays in the code. These results give little reason to choose this augmentation policy for the compact model on visual grounds.  · [Randomisation key](research-results/resolution64/study/seed29-corrected-40k-lines/line-key.csv) · [Seed 28 critics](research-results/resolution64/study/seed28-adaptive-corrected-38k/cross-discriminator.csv) · [Seed 29 critics](research-results/resolution64/study/seed29-adaptive-corrected-40k/cross-discriminator.csv)

## What if every face needs a different match?

Imagine two reference portraits and two generated portraits. One reference has a short fringe and large round eyes. The other has long hair across one eye. If both generated portraits resemble the first, an ordinary nearest-neighbour lookup lets them share the same easy match. A one-to-one assignment makes one of them account for the second reference. The comparison happens in a learned feature space, so its meaning depends on what the features detect.

Take this toy matrix of matching costs. Small numbers mean similar portraits.

| | Generated A | Generated B |
| --- | ---: | ---: |
| Reference 1 | 0.1 | 0.2 |
| Reference 2 | 0.7 | 0.9 |

There are two assignments. Pairing 1 with A and 2 with B costs (0.1 + 0.9) / 2 = 0.50. Exchanging them costs (0.2 + 0.7) / 2 = **0.45**. The solver uses the second assignment. For equally weighted empirical distributions of the same size, at least one optimal linear transport plan is a permutation scaled by the sample weight. This follows from the Birkhoff–von Neumann theorem on doubly stochastic matrices. It lets us solve the finite matching problem exactly. It gives no guarantee about eyes and mouths in generated images. [Peyré and Cuturi, *Computational Optimal Transport*, §2.3, Proposition 2.1](https://optimaltransport.github.io/pdf/ComputationalOT.pdf)

![Peyré's published illustration of optimal matching between sampled points on two one-dimensional distributions](https://www.gpeyre.com/ot4ml/myst/_build/html/build/9400dd2b2326f9aff39c2f1c7415c037.png)

*Published illustration by Gabriel Peyré. Follow one segment from a source point to its assigned target. Sorting solves this one-dimensional example with convex cost. Our portrait features have many coordinates, so the assignment solver uses the entire cost matrix.* [Original figure and interactive explanation](https://www.gpeyre.com/ot4ml/myst/_build/html/matching/)

The local experiment splits 32 real and 32 generated feature vectors into two groups of 16 each. Each vector combines normalised shallow and deep features averaged over a 4 × 4 spatial grid. Cosine cost measures the disagreement. The two within-source terms correct for the fact that independent groups of real portraits also differ. A generator that repeats exactly one drawing has zero within-generated cost and loses the benefit of that subtraction.

```text
M(X,Y) = min over one-to-one assignments π of meanᵢ [1 − xᵢ · yπ(i)]
E = M(real₁,fake₁) + M(real₂,fake₂) − M(real₁,real₂) − M(fake₁,fake₂)
generator loss = adversarial loss + 30 × E
```

Salimans and colleagues use minibatch energy with an adversarially learned metric and regularised transport. Here the feature extractor stays frozen and the assignment is exact. Fatras and colleagues explain how minibatch transport objectives can differ from the full-distribution objective. Individual values in this experiment need not be nonnegative. [Salimans et al., Eq. 7](https://arxiv.org/pdf/1803.05573#page=3) · [Authors’ pipeline in Figure 1](https://arxiv.org/pdf/1803.05573#page=5) · [Fatras et al., AISTATS 2020](https://proceedings.mlr.press/v108/fatras20a.html)

Why 30? At the common 36k checkpoint, the median ratio of the adversarial to transport gradient norm across 12 training batches was 121.81. One quarter of that ratio rounded to one significant digit gives 30. This makes the new signal large enough to affect an update without selecting its weight from validation results. The calibration uses unmixed styles. The training run retains the control's 0.5 style-mixing probability. A small exact-assignment example, finite differences away from assignment ties, and CPU/MPS gradients were checked before training. [Calibration measurements](research-results/resolution64/study/transport-calibration/seed29.csv)

![The first eight latent draws from the compact control and transport objective at 40k](research-figures/transport-40k.png)

| Step | Arm | MMD² ↓ | Precision ↑ | Coverage ↑ | Close pairs ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| 38k | Control | 0.03433 | 0.5352 | 0.3613 | 542 |
| 38k | Transport | 0.02999 | 0.5313 | 0.3711 | 521 |
| 40k | Control | 0.02548 | 0.5156 | 0.4883 | 816 |
| 40k | Transport | 0.02943 | 0.5742 | 0.5039 | 634 |

Each row uses 512 fixed latents. At 40k there are fewer near-identical hashes and slightly more occupied validation neighbourhoods under transport. The 38k preference did not repeat. The transport critic accepted **0/512** of its own averaged outputs, **307/512** outputs from the ordinary generator and **377/512** real images in separate batches.

![The four closest disjoint generated pairs in each model at 40k](research-figures/transport-neighbours-40k.png)

*These pairs were selected for similarity. The eight random columns in the preceding grid answer a different question. All 634 close transport pairs are distinct pixel arrays, and 633 also fall below the first percentile of validation-pair distances in Inception features. Across all pairs, the transport model actually has more close feature pairs than the control, 14,355 versus 12,862. The conclusion about variety depends on the measure.* [Pair counts](research-results/resolution64/study/seed29-transport-40k/repetition.csv)

```sh
python -m scripts.calibrate_anime_transport "$fork" --out outputs/resolution64/study/transport-calibration/seed29.csv
python -m scripts.run_anime_research --seed 29 --generator filtered-demod \
  --resume-from "$fork" --extension 4000 --mix-probability .5 \
  --projected-weight .25 --layout-head pretrained --transport-weight 30
```

Look at the second pair in the top row, columns 3 and 4. Follow the tip of the black fringe between the eyes, then the angle of the jaw. Both features recur in the same positions. The portraits come from latent indices 334 and 378. Their hashes match, while their mean absolute channel difference is 4.87 on a 0–255 scale. About 11.6% of their pixels match exactly in all three channels. A small colour change across many pixels is compatible with the same recognisable drawing.

### Can a familiar pose explain the repeated faces?

Several characters face forward. Could that alone explain why a hash often recognises two drawings as almost the same? Take 512 real drawings and 512 draws from each model. Estimate the tilt of the line between the two eye centres and the ratio of the apparent eye widths using HRNetV2. Divide each measure into thirds using the real portraits. A pair counts only if both faces fall into the same one of the nine bins. Include all portraits. The smallest bin contains 18 for the control, 20 for transport and 19 for validation.

![Nine same-pose bins show substantially higher near-duplicate rates in both generators than in real drawings](research-figures/transport-pose-repetition-40k.png)

Across the nine bins, **4/17,569** real pairs pass the hash threshold. The corresponding raw counts are **581/19,354** in the control and **450/18,403** under transport. Some poses occur more often in each group, so weight each bin's rate by the proportion of the *real* same-bin pairs in that bin. The resulting rates are **0.023% real**, **3.72% control** and **2.23% transport**. For example, a bin that contains a tenth of the real comparison pairs contributes a tenth of its model-specific rate to the final average. Both models repeat drawings far more often under this check. The inference is limited to these two geometry proxies. Expression, crop, hair and detector error can all affect the result. Pairs share portraits, so the pair count is not an independent sample size for a significance test. [Per-bin counts](research-results/resolution64/study/seed29-transport-40k/pose-repetition/rates.csv) · [Per-image geometry](research-results/resolution64/study/seed29-transport-40k/pose-repetition/measurements.csv) · [Validation bin edges](research-results/resolution64/study/seed29-transport-40k/pose-repetition/boundaries.csv)

### Could a judge recognise these faces with its eyes closed?

Remove the colours, poses and locations of facial features from the classifier's input. Give it just 32 numbers per drawing. Each describes the fraction of greyscale image power in one spatial-frequency band. Low frequencies respond to broad changes across the portrait. High frequencies respond to finer variations such as grain or edges. Moving a feature can leave similar band energies, so the classifier has little direct information about whether a mouth is in the right place. Durall and colleagues studied related spectral cues in generated images. [Durall, Keuper and Keuper, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Durall_Watch_Your_Up-Convolution_CNN_Based_Generative_Deep_Neural_Networks_Are_Failing_to_Reproduce_Spectral_Distributions.html)

Fit one logistic regression on 512 real training images and 512 fresh synthetic faces from the control. Fit another using transport outputs. Each sees the same 32 log power fractions, standardised on its own fit set. For evaluation, draw 512 different latents and 512 validation images outside the 512 used for routine monitoring. A control experiment fits and tests the same procedure using randomly assigned groups of real images for both classes. Every fit uses L2 regularisation with the same coefficient. Each model makes its decision from one portrait independently of its neighbours.

| Spectral judge | Evaluated alternative to real | Balanced accuracy | AUC |
| --- | --- | ---: | ---: |
| Trained on real vs real | Another real sample | 0.522 | 0.522 |
| Trained on real vs compact control | Compact control | 0.699 | 0.733 |
| Trained on real vs compact control | Transport | 0.472 | 0.504 |
| Trained on real vs transport | Transport | 0.676 | 0.723 |
| Trained on real vs transport | Compact control | 0.493 | 0.500 |

Try reading the second row as a ranking experiment. If you pick a real drawing and a generated control drawing at random, the classifier gives the real one a higher score in about 73% of pairs. Switch the generator in the third row, and that probability falls to about 50%. A thirty-two-number description can reveal a source-specific signal on fresh images. It cannot establish which character looks better, or whether the training discriminator relies on that same signal. [All held-out scores](research-results/resolution64/study/seed29-transport-40k/held-out-spectral-classifier.csv) · [Reproduction script](../scripts/score_anime_spectra.py)

## A larger generator at the same resolution

So far, each experiment has asked a small generator to rearrange the same few hundred thousand weights. What can a larger synthesis network learn from the same 13,647 training portraits? This system has **5,067,928 generator parameters**, latent dimension 64, style dimension 128, a four-layer mapping network and synthesis widths capped at 256. Its discriminator has 5,854,593 parameters. Both start from random weights. The source is NVIDIA's pinned StyleGAN2-ADA PyTorch implementation. The local training loop uses its network classes and its adversarial, path-length and R1 losses. Sampling holds the layer noise constant and uses ψ = 1. [NVIDIA networks](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/d72cc7d041b42ec8e806021a205ed9349f87c6a4/training/networks.py) · [NVIDIA loss](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/d72cc7d041b42ec8e806021a205ed9349f87c6a4/training/loss.py)

Compare the synthesis paths in Figure 7 of the StyleGAN2 paper. The skip architecture lets a coarser layer contribute colour to the image directly. Later layers can refine that contribution into a more detailed drawing. Path-length regularisation controls how strongly an image tends to respond to a small style change. R1 penalises the squared slope of the discriminator on real training data. Neither term specifies where an anime eye belongs. [Karras et al., Figure 7](https://arxiv.org/html/1912.04958#S4.F7) · [Karras et al., path-length regularisation](https://arxiv.org/html/1912.04958#S3.SS2)

On this Mac the experiment uses 32-bit MPS, batch 16, R1 every 16 steps with γ = 0.0512, path-length regularisation every four steps and a 0.9 style-mixing probability. Light shifts and flips use the checked contiguous implementation. Their adaptive probability starts at zero. NVIDIA's original ADA policy includes more transformations. The upstream logging accumulator uses single precision here because MPS does not support double precision. In an interrupted three-step test, all generator, discriminator and averaged-generator tensors and the four saved random streams matched uninterrupted training exactly at the third step.

```text
real training examples drawn = batch size × training steps
compact at 2,000 steps = 32 × 2,000 = 64,000 examples
larger model at 4,000 steps = 16 × 4,000 = 64,000 examples
```

Before interpreting training, compare CPU and MPS on the same weights, four training portraits, four latents and a fixed image-space perturbation. Relative L2 discrepancies were 0.000002 for generated pixels and at most 0.000250 across three adversarial generator gradients. For the path-length component, the largest of those three gradient discrepancies was 0.001798. The discriminator's initial RGB convolution and final output weight agreed within 0.000004 for the adversarial component. This narrow check exercises fixed synthesis noise, a matched augmentation draw and no style mixing. [Gradient measurements](research-results/resolution64/study/reference-checks/cpu-mps.csv) · [Reproduction script](../scripts/check_reference_gradients.py)

One draw here means one real portrait sampled for an iteration. R1 may reuse the batch and augmentation can change its view. For equal exposure, compare 4k, 8k and 12k larger-model updates against 2k, 4k and 6k compact updates. The mature 40k compact checkpoint has seen 1,280,000 examples. Its exposure would take 80k steps at batch 16. Architecture, width, batch and training protocol all differ, so the comparison measures two systems.

Download the pinned reference source into the ignored local vendor directory. The archive SHA-256 for this run is `e09a4f09499bad8019d87b18b6ce19c91c0ae6d82e8a7af1fc16b22b4f9ebbba`. The upstream source carries NVIDIA's non-commercial licence. The saved training configuration records the SHA-256 of the prepared training array. [Source and licence](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/d72cc7d041b42ec8e806021a205ed9349f87c6a4/LICENSE.txt)

```sh
revision=d72cc7d041b42ec8e806021a205ed9349f87c6a4
mkdir -p runs/vendor
curl -fL "https://codeload.github.com/NVlabs/stylegan2-ada-pytorch/tar.gz/$revision" -o "runs/vendor/$revision.tar.gz"
echo "e09a4f09499bad8019d87b18b6ce19c91c0ae6d82e8a7af1fc16b22b4f9ebbba  runs/vendor/$revision.tar.gz" | shasum -a 256 -c
tar -xzf "runs/vendor/$revision.tar.gz" -C runs/vendor
python -m scripts.train_stylegan_reference --steps 12000 --batch 16 --interval 1000
```

### The first 16,000 examples

![The two systems after drawing 16,000 training examples each](research-figures/reference-exposure-16k.png)

The top row is the compact filtered generator at 500 updates. Its lower face is almost blank. The bottom row is the larger StyleGAN2 generator at 1,000 updates. Hair colour varies, but the same tilted eye line recurs and small speckles cover the cheeks. The early compact checkpoint was reproduced from scratch. All 11 overlapping logged observations through update 500 match its original run for every recorded loss and logit.

In a shuffled panel of 24 images per group, **all 24 from each generator had major visible defects**. The real group had 23 clear and one uncertain. Even at this stage, the larger discriminator accepted **175/512** of its own averaged samples as real, compared with **508/512** real portraits. Its AUC was 0.986. It can usually rank the real faces higher while still assigning many visibly poor samples a positive logit. The compact discriminator accepted **zero** of its own outputs. Both systems had zero measured precision and coverage in the 512-image feature neighbourhood test.

Where did the grain come from? Keep the trained generator, weights and 64 latent inputs fixed. Change only the noise supplied to its synthesis layers. Compare the eye region down a column.

![Fixed, disabled and independently drawn synthesis noise for the same eight early StyleGAN2 portraits](research-figures/reference-16k-synthesis-noise.png)

With fixed noise, frequencies from 24/64 to 32/64 cycles per pixel carry **6.14%** of the measured luminance power. With noise disabled, they carry **0.0068%**. Redrawing the noise gives **5.59%**. Switching off noise changes RGB values by 20.14 levels on average on a 0–255 scale. It reveals a smooth face-shaped patch underneath. The generator still needs to learn eyelids, mouths and varied poses. This intervention explains the visible grain at this checkpoint and prevents mistaking extra high-frequency power for sharper drawing. [Noise measurements](research-results/resolution64/study/seed29-reference-exposure-16k/noise/noise.csv) · [Reproduction script](../scripts/check_reference_noise.py)

### After 32,000 training examples

![Compact and larger StyleGAN2 generators after seeing the same number of training examples](research-figures/reference-exposure-32k.png)

The compact run at update 1,000 has thin, often doubled bands of colour around its eyes. The larger run at update 2,000 has more legible hair shapes, dark upper eyelids and noisy skin. All 24 shuffled portraits from each generator had major visible defects. The real validation batch had 23 clear portraits and one crop without a face. Feature precision was 0.018 for the compact checkpoint and zero for the larger checkpoint.

The larger discriminator gave a positive logit to **7/512** of its own averaged portraits and **391/512** of the compact portraits in separate groups. The compact discriminator accepted **73/512** of its own and **484/512** of the larger model's portraits. In mixed groups, it accepted **507/512** of the larger model's drawings and **494/512** of the real drawings. Its AUC on that comparison was **0.531**. Cross-model acceptance at this stage would tell us very little about whether a drawing has a well-formed mouth.  · [Cross-discriminator counts](research-results/resolution64/study/seed29-reference-exposure-32k/cross-discriminator.csv) · [Feature measures](research-results/resolution64/study/seed29-reference-exposure-32k/metrics.csv)

Compare this noise intervention with the earlier one at 16,000 example draws. The same eight latent inputs now produce two distinct eye-shaped regions and a pointed chin. Their poses still repeat. In the purple face in column seven, the left eye and eyebrow are a single dark patch, and the lower face has almost no visible features. The fixed-noise row adds speckles over that patch.

![The same eight 2,000-step StyleGAN2 portraits with fixed, disabled and resampled pixel noise](research-figures/reference-32k-synthesis-noise.png)

At this checkpoint, disabling synthesis noise reduces the share of luminance power in the highest measured band from **2.49% to 0.30%** across 64 draws and changes RGB values by **10.32/255** on average. The corresponding colour change was **20.14/255** at 1,000 updates. More of the face shape now persists with noise disabled, although most mouths and lower eyelid outlines are undeveloped. [Noise measurements](research-results/resolution64/study/seed29-reference-exposure-32k/noise/noise.csv)

## Can drawing one particular face help the generator invent another?

Imagine a portrait with short blue hair and a raised left eyebrow. The ordinary generator can get a favourable update by producing *some* convincing portrait. It never has to account for that specific eyebrow. Give the generator a second task. An encoder looks at the reference and suggests a region in the 64-dimensional latent space. Draw a code from that region, give it to the same generator, then compare the drawing with the reference. When we ask for a new character, we continue to draw a code from the original normal distribution.

![The encoder, decoder and independent prior draw in Figure 2 of Larsen and colleagues](research-figures/larsen-vae-gan-figure2.png)

*Follow the two downward paths in Figure 2 by Anders Boesen Lindbo Larsen, Søren Kaae Sønderby, Hugo Larochelle and Ole Winther, ICML 2016. The path starting at x encodes an observed image. The path starting at p(z) generates an image without seeing one. Cropped from the authors' diagram. Their discriminator supplies a learned feature space and sees generated samples from both paths. Our auxiliary reconstruction uses frozen features and thumbnail colour. The existing adversarial critics still see ordinary prior draws.* [Original paper and Figure 2](https://proceedings.mlr.press/v48/larsen16.pdf#page=3)

Start both compact arms at the same 36k seed-29 checkpoint. They see the same training batches, random unconditional styles and style-mixing choices. Only the new arm has the encoder and paired loss. The encoder reads the two existing frozen feature maps of each real drawing after pooling to 4 × 4 and normalising. It predicts a mean and a log variance for each latent coordinate. Initially every mean and log variance is zero, so the proposed codes have exactly the same distribution as ordinary random codes. The encoder has no access to validation inputs during training.

```text
ε ∼ Normal(0, I)
z = μ(x) + exp(0.5 × log variance(x)) × ε
paired loss = mean absolute error on 16 × 16 RGB thumbnails
              + 1 − cosine similarity of the two portrait feature vectors
KL per coordinate = meanⱼ 0.5 × [μⱼ² + exp(vⱼ) − 1 − vⱼ], where v is log variance
generator and encoder objective = existing adversarial terms + 20 × (paired loss + 0.05 × KL per coordinate)
```

If one coordinate has mean 1 and variance 1, it contributes 0.5 nats before averaging over coordinates. The KL term makes it costly for the encoder to put every reference in an isolated part of latent space. The generator still has to learn useful shapes for codes we will draw independently. A calibration on 12 train-only batches at the fork gave a median adversarial-to-reconstruction gradient norm ratio of 75.94. A quarter of that ratio rounded to one significant digit sets the reconstruction coefficient to 20. The coefficient 0.05 on the per-coordinate KL is a fixed pilot choice. [Calibration batches](research-results/resolution64/study/posterior-calibration/seed29.csv) · [Larsen et al., ICML 2016](https://proceedings.mlr.press/v48/larsen16.html)

There is an exact identity behind the second evaluation. Let X be a uniformly chosen held-out portrait index. Let q(z) be the equal mixture of all its possible encoded distributions. Insert and subtract log q(z) inside the expected conditional KL to get

```text
Eₓ KL(q(z|x) ∥ p(z)) = I(X; Z) + KL(q(z) ∥ p(z))
```

The first term measures information about which portrait led to a code. The second measures how the overall distribution of encoded codes differs from the normal prior. A good reconstruction can coexist with disappointing random draws if the encoder uses regions the prior seldom visits. For the empirical 512-portrait calculation, the first term is at most log(512), about 6.24 nats. We estimate both terms with eight independent noise draws per portrait, evaluating the full 512-component mixture in log space. The sum can also be checked against the exact average Gaussian KL. [Hoffman and Johnson, *ELBO Surgery*, §3](https://www.cs.columbia.edu/~blei/fogm/2025F/readings/HoffmanJohnson2016.pdf)

The validation comparison uses three ways to choose a code for the same target. The posterior mean is a deterministic reconstruction. A sample near the mean tests whether a little randomness preserves the face. A draw from the ordinary prior gets no information about the target. Shift the target list by one place to test whether the correct pairing matters. That last panel addresses the project objective directly.

```sh
python -m scripts.calibrate_anime_transport "$fork" --objective posterior --out outputs/resolution64/study/posterior-calibration/seed29.csv
python -m scripts.run_anime_research --seed 29 --generator filtered-demod \
  --resume-from "$fork" --extension 4000 --mix-probability .5 \
  --projected-weight .25 --layout-head pretrained --posterior-weight 20
```

### What did the encoder learn?

![Eight real targets, their reconstructions and independent generator draws at 38,000 updates](research-figures/posterior-38k-reconstructions.png)

Cover the first row and try to find the stern, narrow-eyed character in the last column. The encoder passes on something about the pale hair and background. The generator replaces the expression with the same round eyes and small smile it gives several other characters. Hair lightness also links columns two and six to their targets. These observations help interpret the reconstruction loss.

Across 512 validation targets at 38k, the mean reconstruction costs **0.378** against its own target and **0.508** after shifting the targets one place. A random prior draw costs **0.631** and **0.635** respectively. A reconstruction does exploit the input. The paired advantage can come from getting a large patch of hair the right colour. It gives limited credit for reproducing a particular expression. The empirical information calculation assigns **2.32 nats** to portrait index and **25.96 nats** to the mismatch between the encoded mixture and the prior. The analytic conditional KL is 28.20 nats. These mixture estimates describe the 512 sampled references. [Reconstruction costs](research-results/resolution64/study/seed29-posterior-38k/paired/reconstruction.csv) · [Information estimates](research-results/resolution64/study/seed29-posterior-38k/paired/posterior-information.csv)

![Eight unlabelled pairs of unconditional portraits drawn from the same latent input in each pair](research-figures/posterior-38k-blind-pairs.png)

Pick an image from each pair by following the visible eye outlines to the mouth and chin. Each pair uses one shared latent. A separate random assignment determines whether the new generator appears on the left or right. All three picked the reconstruction arm in **01, 02 and 06**, and the ordinary control in **03 and 07**. On **04** we obtained all three answers, including a tie. Its eight pairs remain eight observations.

They do share a face outline. Their random input indices are 280 and 373, their mean absolute channel difference is **25.12/255**, and their 64-bit difference hashes differ in **nine bits**. They fall outside our close-pair cutoff of three bits.

A separate shuffled panel gave each generator exactly **5 clear, 17 uncertain and 2 major** cases out of 24. The validation group had 22 clear, one uncertain and one crop without a recognisable face. Both discriminators rejected all 512 of their own averaged draws when real and generated groups were scored separately. The reconstruction discriminator accepted **505 of 512** drawings from the ordinary generator. The ordinary discriminator accepted **146 of 512** from the reconstruction generator. A positive score can depend heavily on which generator that discriminator saw during training.  · [Discriminator exchange](research-results/resolution64/study/seed29-posterior-38k/cross-discriminator.csv)

### Four thousand paired updates

![The control and reconstruction generators at 40k, using the same eight random codes](research-figures/posterior-40k.png)

The third face in the top row has a broken eye outline. At the same latent the lower row produces a different, more legible face. Columns two and seven in the lower row also show how often a similar pale fringe and eye layout can recur. On a fresh shuffled panel the control had **7 major and 17 uncertain** portraits, compared with **3 major and 21 uncertain** for the reconstruction arm. Neither arm earned a clear rating on this particular panel. The real group had 23 clear and one uncertain. The held-out mean reconstruction cost improved to 0.363, versus 0.520 with mismatched targets. This is better evidence for recovering colour and layout than for drawing every new face convincingly.

| Seed 29 at 40k | Control | Reconstruction arm |
| --- | ---: | ---: |
| Feature precision on 512 independent draws | 0.516 | 0.631 |
| Mean pair cosine distance | 0.240 | 0.226 |
| MMD² | 0.0255 | 0.0280 |
| Close hash pairs out of 130,816 | 816 | 656 |
| Own averaged draws with a positive discriminator score | 0/512 | 0/512 |
| Other model's averaged draws with a positive discriminator score | 204/512 | 460/512 |

The last row reads across discriminators. The control discriminator accepted 204 drawings produced by the reconstruction arm. Its own real validation count was 144/512 in the same separate-batch protocol. The reconstruction discriminator accepted 460 control drawings and 486 real drawings. The two judges can disagree even about exactly the same pixels.

### Repeat from a second training seed

Starting from the seed-28 control at 36k with the same coefficients gives a similar paired reconstruction advantage after 2,000 updates. On the same 512 validation targets, the mean code costs 0.381 for its own target and 0.511 for a shifted target. On this seed the unconditional feature precision changes from 0.666 to 0.615. On seed 29 it had risen from 0.535 to 0.588 at the same step. A single initialisation would give a misleading impression of the precision effect. All other generated drawings were uncertain, and all 24 real validation portraits were clear. [Seed-28 feature scores](research-results/resolution64/study/seed28-posterior-38k/metrics.csv) · [Reconstruction comparison](research-results/resolution64/study/seed28-posterior-38k/paired/reconstruction.csv)

## What happens when we keep one of four drawings?

Look down the ladybug column in the authors' figure. A high-scoring image has a single recognisable shape. In a low-scoring image, a similar colour palette can break into fragments. A score built from photographs might reward some qualities of a drawing while missing the line that separates an eyelid from a fringe. We can test this directly on the anime generator.

![High and low scoring samples from eight BigGAN categories in Figure 8 by Kynkäänniemi and colleagues](research-figures/kynkaanniemi-realism-figure8.png)

*Figure 8, Kynkäänniemi et al., NeurIPS 2019. The authors selected extremes among 1,000 candidates. These are examples from their paper. Our anime experiment below selects one of four candidates in each group.* [Original figure and equation 3](https://proceedings.neurips.cc/paper_files/paper/2019/file/0234c510bc6d908b28c70ff313743079-Paper.pdf#page=8)

Represent a drawing by a vector of measurements. Around each of 1,024 training portraits, draw a ball whose radius reaches its third-nearest training neighbour. Keep the half with smaller radii. For every candidate, compute the largest ratio across these remaining balls.

```text
score(x) = max over retained training centres c of [radius(c) / distance(x, c)]
```

A centre with radius 6 gives a candidate at distance 3 a score of 2. A candidate at distance 12 scores 0.5 against that centre. Here distances use frozen Inception features. Four fresh random latent inputs produce four portraits. For an ordinary draw we keep the first. For the scored draw we keep the one with the largest ratio. This costs four generator draws per returned portrait and changes the sampling distribution. The generator weights stay fixed.

![The first eight quartets, with the ordinary draw above the selected draw](research-figures/realism-four-40k.png)

The bottom row repeats a pink-haired face in columns four and five. This is a side effect we can count. In a batch of 512 returned images, the number of close hash pairs rose from **773 to 1,189**, compared with four in the fresh validation batch. The first proposal already scored highest in 136 of the 512 quartets. In a shuffled visual review, the number of major defects fell from **6/24 to 0/24**. The selected group still had **19 uncertain and five clear** cases. The real group had 23 clear and one crop without a visible face. Each group in this review used distinct random indices.

| 512 portraits per group | Ordinary draw | Best of four |
| --- | ---: | ---: |
| Feature precision | 0.543 | 0.857 |
| Feature coverage | 0.432 | 0.508 |
| Mean pair cosine distance | 0.242 | 0.204 |
| MMD² | 0.0285 | 0.0369 |

The sampler and feature precision use the same embedding network, with separate training and validation references. A gain in that metric is partly expected. The visual counts and increasing repetitions make the trade-off easier to interpret. A sampler can offer a cleaner image on request while the underlying generator still has the same weaknesses. [Proposal scores](research-results/resolution64/study/seed29-realism-sampling-40k/proposals.csv) ·  · [Reproduction script](../scripts/evaluate_anime_realism_sampling.py)

### Can we keep the cleaner drawings and repeat fewer faces?

The score in the previous experiment ranks every drawing on its own. Look at columns four and five of the middle row below. Both win within their own sets, even though they draw almost the same character. Now look at those columns in the bottom row. We make the next winning portrait account for portraits already selected. This adapts maximum marginal relevance, which Carbonell and Goldstein introduced for selecting relevant text without repeating the same information. [Original paper, §2](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf#page=1)

![Three ways to return one drawing from each of the same eight fixed groups of four](research-figures/realism-diversity-40k.png)

Let c = 0.83994 be the 99th percentile of cosine similarity across the 1,024 real training portraits used by the scoring rule. Let s be a candidate's largest cosine similarity to a drawing already chosen. The first choice uses its original score. For the rest, the score drops once s exceeds c.

```text
similarity penalty = clip((s − c) / (1 − c), 0, 1)
selection score = realism score − 0.5 × similarity penalty
```

If a candidate scores 1.10 and its largest similarity is 0.92, its adjusted score is about 0.85. A candidate that scores 1.00 and stays below the cutoff wins. The coefficient 0.5 was set before the comparison. We kept one candidate from each of the original 512 sets, in their original order. The added term changed 205 choices. The mean original realism score dropped from 1.068 to 1.038.

There were four close hashes in the 512-image real validation set. The similarity penalty reduces the repeated outline across this generated batch by 41% relative to score alone. It uses feature similarities, while the hash check uses local pixel gradients. Both reviewed selections still have many uncertain faces, and the real group had 21 clear and three uncertain. The result measures which drawings the sampler keeps from an unchanged generator. [Feature measurements](research-results/resolution64/study/seed29-realism-diversity-40k/metrics.csv) · [Pair counts](research-results/resolution64/study/seed29-realism-diversity-40k/repetition.csv)

```sh
python -m scripts.evaluate_anime_realism_sampling "$control_40k" --diversity \
  --out outputs/resolution64/study/seed29-realism-diversity-40k
```

## Could a face generator bring its geometry across domains?

A narrow-eyed profile and a front-facing smile are easy to tell apart in a photograph. Perhaps some of the layers that place a nose, chin and hairline can give an anime generator a better starting point. We opened a separate transfer arm with the official FFHQ-256 generator, pretrained on face photographs. The anime split and native training resolution remain the same. The transfer arm has **23,819,544 generator parameters**, a 512-dimensional latent and an eight-layer mapping network. Its discriminator starts from random weights. The earlier 5.07-million-parameter system trains from scratch. Their differences in width, prior training, batch size and learning rate matter when comparing their results. [NVIDIA source network](https://github.com/NVlabs/stylegan2-ada-pytorch/blob/d72cc7d041b42ec8e806021a205ed9349f87c6a4/train.py#L294) · [FFHQ dataset description](https://github.com/NVlabs/ffhq-dataset)

![The full FFHQ source, its exact 64 px intermediate output and its fitted native RGB output](research-figures/ffhq-transfer-start.png)

*Source check before training on anime. All faces in this figure are synthetic. Follow the face in the broad hat and the right-facing profile down the same columns.*

The first attempt gave nearly grey squares. The original generator adds RGB contributions at several resolutions. Stopping at its 64 px block removes later contributions to brightness, colour and facial detail. The trimmed network reproduced the original 64 px intermediate tensor exactly on eight held-out inputs. Its mean colour error against the complete generator’s output reduced to 64 px was **57.82/255**. This was a transfer problem even before showing it an anime face.

We fitted a new output using **128 synthetic source portraits**. At 256 pixel positions per portrait, collect the block's 256 style-modulated channels and the missing RGB values. Fit a three-output ridge regression, starting from the original RGB readout. The intercept is free. If X contains those channels plus a final 1 for the intercept, Y holds the missing colours and P leaves the intercept unpenalised, the correction solves

```text
(XᵀX + λP) Δ = XᵀY
new RGB weights = old RGB weights + Δ
```

The correction makes the hat, broad smile and profile visible. The third face has nearly inverted tones and the fifth remains washed out. Error on the same eight held-out codes reaches **56.18/255**. Restoring shapes is only a starting point. During the anime run the generator receives adversarial updates on all its layers, with a nominal learning rate of 0.001 and a fresh discriminator at 0.0025. Batch size is eight. There are no source photographs mixed into the anime training batches.

```sh
source_dir=runs/vendor/transfer
mkdir -p "$source_dir"
curl -fL https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/transfer-learning-source-nets/ffhq-res256-mirror-paper256-noaug.pkl -o "$source_dir/ffhq-res256-mirror-paper256-noaug.pkl"
python -m scripts.prepare_ffhq_prefix "$source_dir/ffhq-res256-mirror-paper256-noaug.pkl" --out "$source_dir/native64-ridge"
python -m scripts.train_stylegan_reference --ffhq-prefix "$source_dir/native64-ridge/ffhq-prefix.pt" \
  --batch 8 --steps 2000 --interval 250 --out runs/style64-study/ffhq-prefix-seed29
```

The preparation script verifies the source SHA-256 before loading it. The hash is `7aa4ddeee38e007ce92a1a0bccd386fc6abba6b5c8692bdbe813d3f1987c0722`. Source and model weights remain local. [Prefix extraction and readout fit](../scripts/prepare_ffhq_prefix.py) · [Native training loop](../scripts/train_stylegan_reference.py)

The seed-29 checkpoint with the pretrained layout head at 36k was visually promising in several early panels. One review marked 23 of 24 clear. Before picking a demo checkpoint, we drew 128 fresh random latent vectors with seed 88311 and 128 validation crops with seed 88312. Seed 88313 selected disjoint image indices for each of the three synthetic groups and the real group, then shuffled the 96 portraits.

![Three native 64 px checkpoints on the first eight shared random inputs](research-figures/finalist-samples.png)

The early clear count did not hold up at the same level under a fresh set of images and a stricter review. The 36k model remains the selected demo among these finalists. Follow the eye outline in the first row's second and third portraits. There is readable structure, and the eyes still vary in their placement and detail. There are no cherry-picked inputs in this grid.  · [Released weight checksums](research-results/inference-weights.json) · [Panel reproduction script](../scripts/review_anime_finalists.py)

The separate seed-28 control finished 40k. Reconstruction raised feature precision from 0.576 to 0.729 and lowered MMD² from 0.0423 to 0.0295. On seed 29 it raised precision from 0.516 to 0.631 while MMD² rose from 0.0255 to 0.0280. Precision improved on both seeds. The MMD² response depends on the seed. [Seed 28](research-results/resolution64/study/seed28-posterior-40k/metrics.csv) · [Seed 29](research-results/resolution64/study/seed29-posterior-40k/metrics.csv)

## Does the judge compare the two eyes?

Consider two individual eyes drawn convincingly. One can still look wrong beside the other, as when one eye is twice as wide on a front-facing portrait. Hair, stylised squinting, winks, head turns, and deliberate heterochromia produce legitimate asymmetry. Think of the desired constraint as agreement with plausible eye pairs for a pose. Wu and colleagues use a related distinction between approximate symmetry of a 3D object and asymmetry visible in the image. [Wu et al., CVPR 2020](https://arxiv.org/abs/1911.11130)

The main compact discriminator is a convolutional image classifier with a minibatch spread feature and one logit per image. The additional PatchGAN-like critic gives an 8 × 8 grid of logits from frozen feature maps. One interior score sees at most 31 × 31 pixels. The pretrained layout critic can aggregate spatial relationships into a whole-face score. It may learn to compare eyes, but nothing in its scalar training target specifies that comparison. The pix2pix authors show the different details encouraged by different patch sizes. [Patch size examples from Isola et al.](https://phillipi.github.io/pix2pix/images/index_facades2_patchsize_variations.html) · [Earlier local-head experiment](#give-broken-lines-a-local-score)

![One eye or both eyes edited in six examples from the held-out validation subset](research-figures/eye-critic-edits.png)

Keep everything fixed outside the eye region. We used 192 real validation crops from 752 that passed approximate near-frontal and both-eyes-open landmark filters. The chosen side is seeded. The edit widens one or both eyes by the same local resampling rule, with scale 1.45 at the centre. A separate operation changes local chroma while preserving mean intensity. We held the main discriminator's minibatch spread constant across edited versions.

| Checkpoint and critic | One eye widened | Both widened | One eye recoloured | Both recoloured |
| --- | ---: | ---: | ---: | ---: |
| 28k whole image | +0.056 | +0.168 | −0.055 | −0.093 |
| 28k patch mean | −0.007 | −0.016 | −0.008 | −0.016 |
| Selected 36k whole image | −0.032 | −0.064 | −0.001 | +0.001 |
| Selected 36k layout head | −0.377 | −0.698 | −0.423 | −0.108 |

Each number is the median change in logit relative to the same unedited image. The local head responds a little to each edit, and penalises touching both eyes more than touching one. In this test its average score gives little evidence that it compares the two. The layout head decreased on 74% of single-eye widening edits and penalised unilateral recolouring more than bilateral recolouring. This test measures sensitivity to precisely these edits. Bilateral edits change about twice as many pixels. A shift in hue can be an intentional design, and interpolation can add texture cues. The scores therefore cannot establish whether a critic understands facial anatomy. [Paired measurements](research-results/resolution64/study/eye-balance/eye-critic.csv) · [Reproduction script](../scripts/check_anime_eye_balance.py)

A stronger next training comparison would keep the whole-face head and add one critic that sees both eye crops simultaneously. First align by the eye-centre line. Measure signed log width ratio, eye openness and apparent pose, then learn the distribution from real pairs. Train the pair head with real pairs and matched, visibly mismatched interventions. Give it a visibility flag or omit occluded pairs from this term. Use real non-matching colour examples, winks and tilted heads as valid cases where appropriate. A global pixel-mirror target would penalise expressive illustrations.

```text
r = log(width_left / width_right)
w_left = 11 px, w_right = 8 px  →  r ≈ 0.318
L_eye = mean(softplus(−D_eye(aligned left crop, aligned right crop)))
```

The width statistic is interpretable even when a pair head uses more information than width. A held-out review should label open frontal eyes, differing pupil size, deliberate winks and occlusion separately, then report major defect rate and coverage. The current experiment tests the judges. Training with that paired-eye head is a proposed follow-up.

## Whole-face balance at different angles

The earlier eye edit showed why local plausibility and whole-face geometry need different measurements. The colourisation project used an L1 loss with a paired target and a 70 × 70 PatchGAN for local plausibility. Its spatial affinity loss applies the colour penalty only when two neighbouring pixels have sufficiently similar luminance. We borrow the gating idea. Apply a geometry penalty only when pose and the landmarks give us a useful comparison. Total variation can suppress speckles, although smoothing near an eyelid can also remove a useful edge. An unconditional generator has no particular ground-truth portrait for a random latent. The analogous reference here is the distribution of landmark arrangements seen in real drawings at similar apparent poses.

A U-Net heatmap predictor is a possible better measurement model. Its low-resolution path can see the entire face, while skips from finer layers retain the location of a small eye corner. A detail-preserving backbone does not by itself establish pose or symmetry. Those relationships need explicit supervision, suitable landmark pairs or both. In this pilot we use the existing frozen landmark probe. [U-Net](https://arxiv.org/abs/1505.04597) · [Multiscale keypoint estimation with stacked hourglass networks](https://arxiv.org/abs/1603.06937)

### Measure the shape and retain the pose

Use the line through the two eye-corner centres to remove rotation. Divide all distances by the distance between those centres. The horizontal displacement of the nose from the midpoint of the cheeks, divided by cheek width, groups the drawings by the direction and apparent amount of head turn. This is an image-space proxy. It has no interpretation in degrees of 3D yaw.

The mirrored residuals use eye corners, brows, jaw, lips and midline points. They exclude the adjustable eyelid points and all iris colours. Suppose the left jaw point lies 0.62 units from the midline and its counterpart lies 0.49 units away. The horizontal mirror residual is −0.13. What counts as unusual depends on the corresponding points in real training drawings at that pose.

```text
mirror residual for one pair = (x_left + x_right, y_left − y_right)
distance = mean absolute difference from the training median residual at this pose
penalty = pose weight × max(0, distance − training 75th percentile)
```

The pose weight goes to zero for the more strongly turned drawings. Valid profiles and wink-like shapes can still enter the adversarial training batches. The eligibility flag applies to the geometry signal. The threshold and residual medians use training landmarks only. [Landmark layout](https://github.com/hysts/anime-face-detector#anime-face-detector) · [Approximate symmetry under viewpoint changes](https://arxiv.org/abs/1911.11130)

We checked the calculation on 1,660 held-out annotations. Translating, rotating and scaling the landmark sets kept the residuals unchanged to within 0.00001. Moving only excluded eyelid points kept their scores identical. Displacing a jaw point and a mouth corner increased the residual in **96.7%** of 1,656 valid shapes. Before the edit, **75.6%** fell inside the training band. After the edit, **34.2%** did. These checks manipulate points and establish what the formula measures. They do not validate the probe on generated images. [Held-out annotation checks](research-results/resolution64/study/pose-balance/landmark-checks.csv)

### Keep faces in the experiment

The original archive includes some crops without a usable face. The pilot uses the original split order and removes seven verified examples, all of which were already flagged by the provider's landmark screen. Crops without confirmed landmarks stay out of this pilot's training and validation. A detector can also miss legitimate profiles or unusual drawings. These are screening counts and approximate geometry flags, not manual labels for the collection.

| Split | Original | Screened | Approximate near-frontal with both eyes open | Share of original |
| --- | ---: | ---: | ---: | ---: |
| Training | 13,647 | 13,473 | 5,881 | 43.1% |
| Validation | 1,697 | 1,660 | 714 | 42.1% |
| Test | 1,685 | 1,653 | 702 | 41.7% |

The last column uses the landmark aperture and pose thresholds. Its complement includes legitimate artwork and uncertain detector estimates. The test count is descriptive only. All pilot comparisons use screened validation. The earlier experiments remain historical results on the original split. [Screening counts](research-results/resolution64/study/pose-balance/screening.csv)

The apparent share also depends on the geometry rule. The strict proxy above uses the vertical and horizontal eye spans, a minimum ratio of 0.22 in both eyes, and a maximum absolute pose proxy of 0.09. The later diffusion audit uses the distance between eyelids over the distance between eye corners, with a minimum ratio of 0.15 in both eyes and a maximum absolute pose proxy of 0.20. The pose proxy is an image-coordinate ratio. The chart applies both geometry rules to the same screened coordinate files. The diffusion audit also requires detector confidence on generated outputs. [Geometry counts](research-results/resolution64/study/pose-balance/aperture-pose-gates.csv)

![Fractions of screened train, validation and test images passing the strict and broader geometry rules](research-figures/aperture-pose-gates.png)

In the screened training split, 5,881 of 13,473 pass the strict proxy. Under the broader geometry rule, 10,891 pass both checks, 2,366 pass the aperture check at other angles, 190 fall below the aperture threshold and 26 have invalid geometry. These counts describe thresholds on coordinates. The dataset would need manual labels to measure the actual number of winks, hidden eyes or faces looking at the viewer.

#### Review suspicious crops

A torso crop passed the landmark screen and entered a validation draw. To find similar mistakes, I inspected all 30 screened train and validation crops marked invalid by the geometry check. I also inspected the 32 largest pose-adjusted residuals among valid crops in each split. Each residual is the mean absolute difference between a face's landmark pattern and the training median for its pose bin. [Candidate review](research-results/resolution64/study/portrait-crop-audit/review.csv)

| Split | Reviewed | Confirmed crops without a usable face | Size with the new exclusions |
| --- | ---: | ---: | ---: |
| Training | 58 | 4 | 13,469 |
| Validation | 36 | 4 | 1,656 |

Three training cases and one validation case failed the geometry check. The other four passed it. The reviewed groups oversample outliers, so these counts describe the audit sample. The exclusion list targets torso and clothing crops. It keeps portraits with visible faces across unusual expressions, occlusions and poses. [Reviewed exclusions](research-results/resolution64/study/portrait-crop-audit/exclusions.csv)

Diffusion training can apply the exclusions with `--reviewed-exclusions docs/research-results/resolution64/study/portrait-crop-audit/exclusions.csv`. The loader preserves the order and split assignment of every retained example. The saved training configuration records the actual paths used for exclusions. Earlier checkpoints retain their original training scopes.

#### How often are both eyes open?

Across all **13,469** screened training crops with landmark coordinates, **10,891 (80.86%)** were near frontal with both eyes above the aperture cutoff. **2,365 (17.56%)** had both eyes above the cutoff and showed a turn. Both groups appear in validation at comparable rates. The remaining categories include narrow eyelid openings and unreliable geometry. [Full split counts](research-results/resolution64/study/pose-coverage/split-summary.csv)

![Pose and eye aperture groups for the screened train and validation images](research-figures/pose-coverage.png)

We divide the upper-to-lower eyelid distance by the eye's corner-to-corner width. The ratio is unitless, so doubling the crop size leaves it unchanged. We use a cutoff of 0.15 for each eye. The absolute pose score is compared with 0.2 after accounting for face roll, scale and the nose's position between the cheeks. It is a geometric proxy for head turn. A frontal head can still look off-camera. A low aperture can come from a wink, a narrow eye style or an uncertain label. All these valid crops stay in the split. [Audit script](../scripts/audit_anime_pose_coverage.py)

### The matched training pilot

Both arms start at the selected 36k checkpoint. Both use the same 13,473 screened training crops, seed 29, a batch of 32 and the original style-mixing and critic settings. The second adds the pose-balance penalty at weight 4 for 1,000 further updates. The frozen probe passes gradients to the generator. For a given update, the pose bin and pose weight are held constant in that gradient.

```sh
python -m scripts.run_anime_face_balance "$fork" --probe "$probe" --steps 1000 \
  --out runs/style64-study/face-balance-pilot
python -m scripts.evaluate_anime_face_balance runs/style64-study/face-balance-pilot \
  --probe "$probe" --out outputs/resolution64/study/face-balance-pilot
```

The checkpoint alone cannot show whether eyes became easier to read. We compare the face-geometry residual alongside the rate at which the probe can measure it, hold the latent inputs fixed and inspect shuffled portraits. A model can lower its own training score by favouring the cases that receive less weight. The visual comparison and pose distribution are the safeguards against interpreting that shortcut as improvement.

### Did the pilot improve the drawings?

![The control and pose-guided continuation at the first eight fixed latents](research-figures/whole-face-balance-pilot.png)

| Result at 37k | Control | Pose-guided |
| --- | ---: | ---: |
| MMD² on 512 screened validation and 512 sampled portraits | 0.0308 | 0.0454 |
| Feature precision | 0.584 | 0.357 |
| Feature coverage | 0.381 | 0.236 |
| Close difference-hash pairs in 512 samples | 993 | 782 |
| Generated portraits with a positive pose weight | 480 | 438 |
| Mean residual beyond the permitted range | 0.00101 | 0.00210 |

Both arms finished with identical data-sampling and style-mixing RNG states. The screened real group had 23 clear portraits and one uncertain. These are small, overlapping forms of evidence.

The guided model reduced the number of outputs that received the geometry term. Even on valid measurements, it increased the mean excess over the reference band. The same frozen network supplies the training signal and these geometry readings, so a predicted shape does not prove the portrait contains visible features. The penalty itself was small, with median 0.00056 before weighting over 21 logged updates. Coverage and feature precision both fell. We retain the 36k demo checkpoint and treat this short single-seed experiment as evidence against adopting this particular loss. [Feature measurements](research-results/resolution64/study/pose-balance/feature-metrics.csv) · [Shape readings](research-results/resolution64/study/pose-balance/shape.csv)

A useful follow-up is to give the generator spatial evidence before it draws. A small U-Net can first learn to reconstruct real portraits from landmark heatmaps and masked inputs, with a loss on the regions whose contours are missing. Test whether it reconstructs an occluded eye when given the appropriate landmarks and preserves a wink when given a different heatmap. In the later generator, sample pose and face geometry from the screened training distribution. Earlier landmark-conditioned trials attached weak geometry to selected synthesis layers. A paired reconstruction task with a spatial input provides a direct check that the network actually uses that structure. Judge any later samples with an independent keypoint estimator and a pose-stratified visual review. [U-Net](https://arxiv.org/abs/1505.04597) · [Earlier spatial conditioning trial](#put-the-condition-on-a-spatial-grid)
