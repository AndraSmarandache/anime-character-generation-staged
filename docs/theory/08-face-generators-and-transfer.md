# What photorealistic face models learn

In our anime grids, a face can have a convincing silhouette and still lose an eyeglass rim where it meets a strand of hair. At the same 64 × 64 resolution, a denoiser trained on human portraits can keep both rims, the nose bridge and the direction of the eyes in a coherent drawing. The lower resolution limits the finest details. It still leaves enough pixels to learn how these pieces fit together.

![Eight synthetic human portraits from NVIDIA's native 64 px FFHQ model](figures/ffhq-edm-source.png)

*Eight generated portraits. We loaded the complete official unconditional FFHQ EDM and used the project’s Heun sampler with 12 steps and seed 226501. Nearest-neighbour enlargement makes the original pixels visible. These are outputs from the source model before anime training. [NVIDIA checkpoint and sampling instructions](https://github.com/NVlabs/edm#generating-images)*

The native 64 px FFHQ model has **61.8 million** parameters. FFHQ contains **70,000** aligned human portraits, and NVIDIA lists about four days on eight V100s for its 64 px recipe. Our compact denoiser has **9.9 million** parameters and trains on about **13,500** screened anime drawings. These runs share an output size and aspects of the EDM recipe. They differ in network capacity, training distribution and compute. The clean features in the first row show what 64 pixels can express when a model learns to allocate them well. [Official FFHQ dataset](https://github.com/NVlabs/ffhq-dataset#overview) · [NVIDIA training settings](https://github.com/NVlabs/edm#training-new-models) · [Compact model recipe](07-diffusion-models.md#our-model)

## StyleGAN2 uses several scales

Picture a sketch of a head at 8 pixels across. It can tell you where the chin and the hair sit, and how far the nose is from the silhouette. At 64 pixels, the drawing can also show an eyelid, the side of a frame and a thin strip of highlight. StyleGAN2 builds features at progressively finer scales. In its skip generator, several scales contribute to the final RGB output. Each block also uses the latent style to modulate its convolution weights.

```text
style-adjusted weight = style × convolution weight
demodulated weight    = style-adjusted weight / √(sum of its squared weights + ε)
```

The denominator is computed per output channel. A large style coefficient can favour one input channel without letting the total filter energy grow by the same factor. The paper also regularises how the image changes under small latent moves. Our smaller GAN borrowed demodulation and tested several output layouts. The complete architecture, training budget and FFHQ photographs also contribute to the paper's results. [StyleGAN2, sections 2–4](https://arxiv.org/html/1912.04958v2)

![Random synthetic FFHQ portraits shown in the StyleGAN2 paper](https://arxiv.org/html/1912.04958v2/figures/uncurated/ffhq-cfg-f-seed6600-psi50.jpg)

*FFHQ panel from StyleGAN2 Figure 12, configuration f with truncation ψ = 0.5. Smaller ψ favours style vectors closer to the centre, which matters when comparing its pictured variety with our ordinary draws. [Original figure](https://arxiv.org/html/1912.04958v2#A1.F12)*

## The inputs have face geometry too

FFHQ's alignment code builds a crop using the two eye centres and the midpoint of the mouth. The distances set the crop size, and the two directions can orient its frame. That gives the generator a more consistent view of where to draw the face while preserving a smaller far eye in a turned head. When the training set is small, StyleGAN2-ADA also adjusts the amount of random augmentation applied to real and generated images on their way to the discriminator. This gives the critic fewer opportunities to learn the quirks of individual training crops. [FFHQ alignment code](https://github.com/NVlabs/ffhq-dataset/blob/master/download_ffhq.py#L242-L285) · [StyleGAN2-ADA, sections 2–4](https://arxiv.org/abs/2006.06676)

Anime Faces is already cropped at 64 × 64. A second full alignment would interpolate fine lines and sometimes cut off hair, and its landmark detections can be unreliable on closed eyes. A transferable idea is to measure the original crop's eye-line, face scale and head angle, then see which of those distributions the model fails to reproduce. A 2D conditioning trial can keep the original pixels and present one plausible placement of the eyes, nose and mouth during generation. The separate [pose-guide experiments](07-diffusion-models.md#move-the-pose-guide-to-20000-updates) test this idea on the screened split.

## Head turns change what is visible

Try imagining a face turned a little to the right. The eye farther from the camera occupies fewer pixels, the bridge of the nose moves across the face and some of the cheek disappears. The two eyes can still point in the same direction. A wink changes just one eye on purpose. A rule that penalises every unequal pixel pair would treat both valid cases as errors.

In a pinhole camera, the projected width of a small segment parallel to the image plane is `f × width / depth`, where `f` is focal length in pixels. If two equal segments are at depths 1 and 1.25, the farther segment takes up 80% of the width of the nearer one. A head turn also changes the surface orientation and which pixels are visible. This is why a ratio measured on a frontal portrait needs a different interpretation on a turned face.

EG3D handles camera changes by generating a 3D-aware representation before rendering. For a point `p = (x, y, z)`, the renderer samples features from the XY, XZ and YZ planes. A small network reads their sum to estimate density and features at `p`. Changing the camera changes the rays through the same representation. The authors also let their discriminator see both the native rendering and the final image, which discourages the detail layers from changing the expression as the camera moves. [EG3D paper](https://arxiv.org/abs/2112.07945) · [Author demonstrations](https://nvlabs.github.io/eg3d/#videos)

![The EG3D paper illustrates sampling from three orthogonal feature planes](https://nvlabs.github.io/eg3d/media/representation/implicit-explicit.png)

*Diagram from the EG3D project page. Follow a camera ray to a point, then follow that point to its feature lookup on each plane. [Original diagram and explanation](https://nvlabs.github.io/eg3d/#videos)*

EG3D learned from single photographs and estimated approximate camera poses from landmarks. Adding noise to those estimates still produced useful 3D structure in its ablation. Our split has single cropped drawings and our detector supplies 2D landmarks. The [landmark adapter](07-diffusion-models.md#move-the-pose-guide-to-20000-updates) used those points to guide head turns. That gives us a way to ask for a different pose and measure the result with the same view-sensitive checks. [EG3D pose ablation](https://arxiv.org/html/2112.07945#as1_S1.SS4)

Watch the corners of the mouth as the camera moves in the authors' dual-discrimination video. With only the final image to judge, the detail layers can move the smile even though the underlying face stays fixed. With both images as input, the critic can judge the combination `D(final image, upsampled raw rendering, camera)`. In our 2D setting, an analogous diagnostic is to ask whether an improvement survives pooling from 64 to 32 px. A clearer lash may disappear in the smaller image. An eye in the wrong position remains a layout problem. This diagnostic gives us two scales to inspect with the existing model. [EG3D dual discrimination, videos 4–5](https://nvlabs.github.io/eg3d/#videos)

Our baseline GAN gives each whole image one discriminator score. We also tested a local head inspired by PatchGAN. It can penalise a broken eyelid inside its receptive field. Comparing the two eyes requires a signal that sees their relationship. In our controlled eye edits, the whole-face layout head reacted to unilateral recolouring more strongly than to the bilateral edit. The local scores offered little evidence of that distinction. Ordinary EDM learns by reconstructing a clean drawing from a noisy one and has no discriminator. [Pix2pix patch-scale examples](https://phillipi.github.io/pix2pix/images/index_facades2_patchsize_variations.html) · [Eye edits and critic responses](../64px-training-study.md#does-the-judge-compare-the-two-eyes) · [EDM loss](07-diffusion-models.md#our-model)

### Show the model more than frontal faces

PanoHead started with FFHQ, where most photographs are within 60 degrees of a frontal view. The authors added 4,000 back-of-head images and 15,000 wide-angle head images to cover views the original collection rarely shows. They also gave the discriminator the full RGB rendering, a lower-resolution RGB rendering and a foreground mask. The mask helps the model learn where hair and head end even when the background changes. [PanoHead, §§3.2 and 4.1](https://arxiv.org/html/2303.13071v1#S3.SS2)

![PanoHead compares head geometry and renders with and without a foreground mask in the discriminator](https://arxiv.org/html/2303.13071v1/tridisc.png)

*An et al., Figure 3, CC BY 4.0. Compare how the hair separates from the background in panels a and b. [Original figure](https://arxiv.org/html/2303.13071v1#S3.F3) · [Authors' rotating-head demos](https://sizhean.github.io/panohead)*

Anime faces have a related problem at a smaller scale. A generator trained on mostly centred crops can produce few turned faces, or it can draw them with one eye that still looks frontal. We can measure which turns the generator produces and inspect failures within each group. At this resolution, full-face geometry also has to allow for hair and glasses covering part of the eye. AniGAN's portrait translation provides a related example. It keeps the arrangement of the head while learning to change particular shapes such as the eyes. Its discriminator has shared layers as well as domain-specific branches for photos and anime. [AniGAN, §§3.1–3.2](https://arxiv.org/html/2102.12593#S3)

In the screened training split, **80.86%** of the crops are estimated to be near-frontal with both eyes open, and **17.56%** to show a turn with both eyes open. The remaining categories include narrow openings and uncertain geometry. The labels are based on landmarks and measure neither gaze direction nor an animator's intent. [Screened split audit](../64px-training-study.md#how-often-are-both-eyes-open)

### Check head turns with two landmark models

First rotate the estimated points so the eye line is horizontal. Divide the horizontal distance from the mid-cheek point to the nose by the cheek width. A 3 px offset across 24 px gives a score of 0.125, in the near-frontal group. A 6 px offset gives 0.25, outside the group. This is a unitless pose proxy and camera yaw in degrees would require calibration. We compare two landmark models on 64 portraits per group and keep their disagreements visible. [Pose proxy](../../src/face_balance.py) · [Audit script](../../scripts/audit_generated_pose_coverage.py)

| Group | Both estimate a turn | Both estimate near frontal | Unresolved or disagreement |
| --- | ---: | ---: | ---: |
| Held-out drawings | 6 | 49 | 9 |
| Compact EDM | 4 | 47 | 13 |
| EDM with autoguidance | 5 | 48 | 11 |
| TWDNEv3 resized | 0 | 18 | 46 |
| TWDNEv3 cropped | 0 | 21 | 43 |

In the TWDNEv3 crops, the external detector reads **16** turns and rejects **26** faces. The local probe reads **3** turns. The two models agree on the direction of **zero** turns. On the same portraits before cropping, the external detector rejects **34**. Framing affects what the probes can measure. [Counts by detector](../research-results/resolution64/study/human-face-pose-audit/pose-coverage.csv) · [Fixed held-out IDs](../research-results/resolution64/study/diffusion-40000-fresh-400031-review/reference-indices.csv)

![Twenty-four shuffled 64 px anime portraits with model labels hidden for the head-turn review](figures/human-face-pose-audit.png)

*Twelve cropped TWDNEv3 portraits and 12 compact EDM draws, shuffled with seed `402062`. Borderline tilts and occlusions leave room for judgment. This check shows why we keep a visual review when evaluating pose coverage on a new generator. *

Reproduce the count with the archived validation IDs, the 40,000-update ordinary and 1.15-guided draws from seed `400031`, and the two TWDNEv3 arrays from the [crop comparison](#what-survives-an-eightfold-reduction). Pass each draw as `--group "LABEL" FILE`, and use `--probe` with the eight-epoch seed-29 landmark checkpoint. The exact labels in the table are optional CLI group names.

### Follow the features as the head moves

Watch a strand of hair in the two author videos. In the StyleGAN2 sample, some fine texture stays tied to screen pixels while the head changes. In StyleGAN3 the texture moves with the face. The authors changed how the generator filters signals between resolutions. In the ideal case, translating an input feature field by `δ` produces the same result as translating the output by `δ`, written `G(Tδ x) = Tδ G(x)`. This is a property of the synthesis network under spatial translation. EG3D addresses a related visible problem with a different input, the camera pose. For our still 64 px portraits, the takeaway is to check geometry, linework and motion coherence separately. The StyleGAN3 paper reports similar FID to StyleGAN2 alongside visible differences in motion. [Author videos, 1a and 1b](https://nvlabs.github.io/stylegan3/#videos) · [StyleGAN3 paper, §§2–3](https://arxiv.org/abs/2106.12423)

## Watch the scale of a denoiser

Our U-Net follows a pattern used in diffusion models such as ADM. A residual block keeps a skip signal `s` and learns an update `r`. The block returns `(s + r) / √2`. If both signals have unit root mean square (RMS) and their cross-term is zero, that scaling gives the sum unit RMS too. A learned branch can grow past the scale of the skip. The division scales both branches equally, so it leaves their relative strength unchanged. [ADM architecture ablation](https://arxiv.org/abs/2105.05233) · [Project residual block](../../src/diffusion.py)

```text
RMS(a)² = mean(a²)
RMS((s + r) / √2)² = (RMS(s)² + RMS(r)² + 2 × mean(s × r)) / 2
```

For example, if the skip has RMS 1 and the update has RMS 3, a zero cross-term gives an output RMS of √5 ≈ 2.24. EDM2 modifies convolutions, activations and the joins between branches to keep their magnitudes predictable on average. In the authors' ImageNet-512 ablation, changing the learned layers reduced FID from 6.96 to 3.75 at similar compute. They subsequently changed the optimizer dynamics and fixed-function layers. [EDM2, sections 2.2–2.5 and Table 1](https://openaccess.thecvf.com/content/CVPR2024/html/Karras_Analyzing_and_Improving_the_Training_Dynamics_of_Diffusion_Models_CVPR_2024_paper.html)

![NVIDIA graphs showing activation and weight scales during three stages of the EDM2 redesign](https://developer-blogs.nvidia.com/wp-content/uploads/2024/03/magnitude-preserving-layers-graphs.png)

*NVIDIA's training curves show the effect of adding magnitude-preserving layers and then controlling weight scale. [Original figure and explanation](https://developer.nvidia.com/blog/rethinking-how-to-train-diffusion-models/)*

In the compact anime model we measured both branches just before addition in one early encoder block, the final block in the bottleneck and the last decoder block. All four EMA snapshots saw the same 12 screened validation crops and the same Gaussian draws at each of three noise levels.

![Line chart of residual-to-skip RMS for three noise levels at four native anime checkpoints](figures/diffusion-edm-decoder-branch-scales.png)

For the last decoder block, the ratio at σ = 2 rose from **1.36** at 2,500 updates to **2.91** at 37,500. At σ = 0.1 it moved from **0.77** to **0.70** between those endpoints. In the bottleneck, the ratio at σ = 2 stayed between **0.71 and 1.11** across the four snapshots. These observations describe the balance of signals in three blocks. To test the link with facial coherence would require a matched training comparison where the branch scaling changes and face quality is assessed on shared noise and held-out drawings.

```bash
python -m scripts.audit_anime_diffusion_magnitudes "$edm"/ema-{002500,010000,020000,037500}.pt \
  --exclude-validation docs/research-results/resolution64/study/diffusion-35000-review/excluded-references.csv \
  --out "$audit_out" --seed 375061
```

Set `edm` to the ordinary base-64 training directory and `audit_out` to a new directory. [Raw branch measurements](../research-results/resolution64/study/diffusion-edm-branch-scales-375061/branch-scales.csv) · [Validation crop IDs](../research-results/resolution64/study/diffusion-edm-branch-scales-375061/validation-crops.csv) · [Executed notebook](../../notebooks/02_stylegan_baseline_and_extensions.ipynb)

## Which weights came from somewhere else?

| Component | Starting point |
| --- | --- |
| Project GANs at 32 and 64 px and the compact EDM | Random weights followed by training on the anime split. Later arms may continue an anime checkpoint. |
| GAN perceptual loss and projected critics | A frozen ImageNet SqueezeNet feature extractor in the corresponding arms. |
| Feature metrics | A frozen ImageNet Inception network. |
| External landmark detector | Published anime landmark weights used for geometry measurement. Several probes use source landmark annotations and are fitted separately. |
| FFHQ GAN pilot | NVIDIA's pretrained 256 px StyleGAN2-ADA generator, cut at the 64 px block. The anime discriminator was random at the start. |
| FFHQ diffusion transfer | The complete pretrained NVIDIA 64 px SongUNet and its RGB output. |
| External anime references | Two public native 64 px anime GANs and a public native 512 px StyleGAN2. Their weights are used for inference comparisons. |
| Native anime GAN transfer | Both the complete WideMax 64 px StyleGAN2 generator and its discriminator start from published anime weights. The fine-tuning keeps the earliest critic layers frozen. |

The [matched 64 px comparison](#what-survives-at-the-same-resolution) shows the complete human diffusion checkpoint, its anime fine-tune and the anime model trained from scratch on the same starting noise. Follow the eyes and eyeglass rims in column five to see which details survive the change of domain.

The next transfer comparison tests a randomly initialised generator and a pretrained one with the same architecture, each using a fresh critic, the same update budget and the same screened crops. This isolates generator initialisation. The proposal used early blocks from the 512 px anime checkpoint. Our [RGB prefix test](#does-the-64-px-stage-already-draw-a-face) shows how much line information that cut discards. The intact [native anime GAN](#adapt-the-native-64-px-anime-gan) offers a 64 px starting point for the comparison. Its published-weight probe already shows why a familiarity score alone falls short as evidence of improved anatomy.

In the [FFHQ GAN pilot](../64px-training-study.md#could-a-face-generator-bring-its-geometry-across-domains), the 64 px tensor was exactly the tensor that the source generator produced at that stage. With the later RGB contributions removed, its mean error against a downsampled full output was 57.82 levels out of 255 on eight fixed inputs. A fitted RGB readout recovered some visible structure and reduced the error to 56.18. That experiment tested a severed generator and a new critic. In published FFHQ-to-anime transfer, FreezeD fine-tuned an intact StyleGAN and froze early discriminator layers on a different anime collection. [Mo et al., section 3.1](https://arxiv.org/abs/2002.10964)

![Miku portraits generated by the authors of FreezeD after adapting a human-face StyleGAN](https://raw.githubusercontent.com/sangwoomo/FreezeD/master/resources/stylegan/miku.png)

*An author-supplied example of FFHQ-to-anime transfer on one character. FreezeD adapted the unconditional GAN separately for each class, using a 256 px source and 50,000 fine-tuning updates. A single-character training set gives the generator a narrower range of targets than our full 64 px split. [Original examples](https://github.com/sangwoomo/FreezeD#more-generated-samples-stylegan) · [Experiment details](https://arxiv.org/abs/2002.10964)*

### Transfer how the pose changes

Sushko et al. adapted a complete human-face StyleGAN2 to a 10-image anime set at 256 px. For the same random input `z`, they project the 32 × 32 intermediate features onto a random tensor `y`. They penalise the distance between the source and target gradients of that projection with respect to `z`.

```text
L = λ × E[ ‖ ∇z⟨features_source(z), y⟩ − ∇z⟨features_target(z), y⟩ ‖₂ ]
```

Imagine a small change to `z` that turns a head in the source. The penalty encourages a related change in the adapted model's intermediate features, while the anime critic can demand larger eyes or different shading. The authors train that critic at several scales to judge both texture and shape. Their 10-image experiment uses different data and training from ours. It gives a concrete example of retaining pose variation across the two domains. [Method, §§3.1–3.2](https://arxiv.org/html/2308.09717#S3) · [Results, §4.1](https://arxiv.org/html/2308.09717#S4.SS1)

| Human-face source | Adapted anime output |
| --- | --- |
| ![Generated human portrait from the source generator](https://arxiv.org/html/2308.09717v1/figures/qualitative_results/ffhq-anime/source/p_2_000000.jpg) | ![Generated portrait from the adapted anime generator on the same input](https://arxiv.org/html/2308.09717v1/figures/qualitative_results/ffhq-anime/ours/p_2_007000.jpg) |

*One corresponding pair of author examples from Figure 3. The larger grid shows how different adaptation methods treat the same starting inputs. [Full comparison](https://arxiv.org/html/2308.09717#S3.F3)*

## Transfer the drawing, keep the whole denoiser

The official FFHQ source has 61,805,571 parameters, and NVIDIA lists about four days on eight V100 GPUs for the equivalent reference training run. It already draws 64 px RGB across views and expressions, so we can keep its output path intact. For a clean comparison, every arm uses the same source checkpoint, anime crop ledger, training batch stream, noise distribution and evaluation seeds. One arm adjusts the 32 and 64 px decoder blocks. Another adjusts the attention projections. The third updates all parameters. The first tests how far changing the fine synthesis stages can shift the style. The second gives interactions between distant features a direct way to change. The full arm measures what additional flexibility buys at the same update count. The published attention experiment motivates this comparison. Their adapter method and datasets differ from our simple projection-only arm. [NVIDIA training settings](https://github.com/NVlabs/edm#training-new-models) · [Moon et al., sections 2–3](https://openreview.net/pdf/69465025bc204b6feab6aba59f4cfc7766622b53.pdf)

```text
noisy input  = anime portrait + σ × random noise
training loss = w(σ) × mean squared error(denoised input, anime portrait)
w(σ)         = (σ² + 0.5²) / (σ × 0.5)²
```

A small σ asks the model to repair fine details already visible in the crop. A larger σ leaves it to reconstruct more of the face from context. The same denoising objective applies to all arms. Rims, gaze, mouth shape and the hair boundary can fail independently. Held-out feature coverage and near-neighbour counts guard against trading variety for a few clean examples. [EDM objective](https://arxiv.org/abs/2206.00364)

### The decoder-only pilot

The first arm updated **15,477,123** of the **61,805,571** parameters for 240 batches of four. Its first eight samples retain some source clothing, glasses and the angle of the head. Several eyes disappear into the shading, and the open smiles lose their contours. The source prior survived in some coarse details, alongside major defects in the anime outputs. [Configuration](../research-results/resolution64/study/ffhq-edm-transfer-decoder-226501/config.json) · [Training log](../research-results/resolution64/study/ffhq-edm-transfer-decoder-226501/losses.csv)

![The first eight matched outputs before and after adapting the high-resolution decoder](figures/ffhq-edm-transfer-decoder.png)

### Compare all three fine-tuning arms

All three runs produced the same starting FFHQ pixels on the same 16 noises. The following rows show the first eight of those noises after 240 updates. Training all 61.8 million parameters gave the lowest mean denoising loss over the last 60 batches. Updating only the 1.58 million attention projection parameters moved the colours and contours very little. Its median per-image RGB change from the source was **4.46** levels, compared with **28.32** for decoder-only and **34.51** for full training. [Training readings](../research-results/resolution64/study/ffhq-edm-transfer-matched-226502/training-summary.csv) · [Source changes](../research-results/resolution64/study/ffhq-edm-transfer-matched-226502/source-rgb-summary.csv)

![The same eight native FFHQ inputs with three fine-tuning subsets](figures/ffhq-edm-transfer-matched.png)

Every selected image came from the full arm. The attention row still resembles photographs of people, and the other two rows show several distorted faces. At four crops per update, this pilot used only 960 training draws per arm, drawn with replacement from 13,469 screened crops. We use full adaptation for the next longer test.

### Apply part of the learned weight change

Both checkpoints use the same architecture, so each updated parameter has a matching source value. Try keeping a fraction of the update for every parameter. The fractions change how much of the FFHQ source remains in the samples. They also make it clear that a smooth change in the weights can produce a large change to the eyes or expression. [Weight interpolation in ESRGAN, section 3.4](https://openaccess.thecvf.com/content_ECCVW_2018/papers/11133/Wang_ESRGAN_Enhanced_Super-Resolution_Generative_Adversarial_Networks_ECCVW_2018_paper.pdf)

```text
weights at α = source weights + α × (adapted weights − source weights)
```

Across eight shared noise inputs from seed 226502, median RGB change from the FFHQ source rose from **8.13** at α = 0.25 to **16.94** at α = 0.5 and **34.26** at α = 1. The intermediate rows still resemble photographs in several columns and have visibly garbled patches in others. The sample count is small. The CPU interpolation draws use the same noise and schedule as the Apple GPU endpoints. [Measured source distance](../research-results/resolution64/study/ffhq-edm-parameter-interpolation-226502/source-distance.csv)

![Eight seeds with the source, two weight interpolations and the full fine-tuned checkpoint](figures/ffhq-edm-interpolation.png)

### Start the anime denoiser from a synthetic portrait

There is a second way to borrow structure without updating either model. Start with an FFHQ output, add noise and let the anime denoiser draw from there. This is the opening move of SDEdit. Our test uses the project's deterministic Heun solver after that perturbation. [Meng et al., SDEdit method and diagrams](https://sde-image-editing.github.io/)

```text
portrait start = synthetic FFHQ portrait + σ × ε
noise control  = σ × ε
ε              = the same standard Gaussian draw for each pair
```

We used the 22,500-update anime EMA on 16 starting portraits, with σ set to 1.25 or 3. A third comparison used the ordinary sampler starting at σ = 80, with the same Gaussian seed. Averaging each 8 by 8 pixel block, the portrait starts stayed much closer in colour to the FFHQ output. The mean coarse RGB error was **8.71** at σ = 1.25 and **16.48** at σ = 3, compared with **64.51** for the ordinary draw. The visual check assesses drawing coherence separately. The guide often leaves the profile and large colour fields intact while breaking pupils, glasses or mouth contours. The ordinary anime draws look more coherent in the paired display. [Coarse RGB measurements](../research-results/resolution64/study/ffhq-edm-portrait-start-226702/source-residual.csv)

![Synthetic source images, ordinary anime samples and two edits with stronger source retention](figures/ffhq-edm-portrait-start.png)

Run the [portrait-start comparison](../../scripts/compare_anime_portrait_starts.py) with the 22,500-update anime weights, the `ffhq-source.npz` from the decoder arm, `--sigmas 1.25 3 --steps 18 --seed 226702 --device cpu`. Use [ordinary sampling](../../scripts/sample_anime_diffusion.py) with the same seed, 18 steps and `--count 16` for the long noise schedule.

### Let FFHQ denoise only at high noise

The first test inserted a finished human face. Here both branches start from ordinary Gaussian noise. FFHQ denoises while σ is at least 8, and the anime EMA takes over below 8. The idea is to draw the coarse layout with one model and finish the lines with another. In eDiff-I the experts train on the same target domain and specialise by noise interval. This pilot switches between independently trained domains. [Balaji et al., denoising experts](https://research.nvidia.com/labs/cosmos-lab/ediff-i/#denoising-experts)

![Eight shared starting noises with an ordinary anime draw and FFHQ denoising above sigma 8](figures/ffhq-edm-high-noise.png)

The handoff changed a median **42.88 RGB levels per pixel** across 16 matched draws. Some layouts stayed recognisable, especially the light hair in column 5. Other faces have dark strips that cover a whole eye, fragmented cheeks or no readable mouth. The standard anime denoiser gave stronger portraits on this panel. The next comparison lets the intact FFHQ architecture learn the target domain instead of switching priors during sampling. [Paired RGB changes](../research-results/resolution64/study/ffhq-edm-high-noise-226702/paired-rgb-mae.csv)

To reproduce the handoff, use the same CPU noise draw from seed 226702. Pass the intact FFHQ model as `conditioned_model` and set `condition_min_sigma=8` in the [shared solver](../../src/diffusion.py). Use the 22,500-update anime weights as the main denoiser and take 18 Heun steps.

## Anime-specific reference models

Published anime systems also benefit from matching the training data to the intended crop. The Danbooru2019 portrait release reports 302,652 face-centred crops with visible hair, ears and necklines, screened for quality. Yang et al. trained their anime StyleGAN on Danbooru and collected cropped attribute datasets for tasks such as controlling mouth opening and hair. A closer match to our scale is the independent 64 px StyleGAN run reported by Maxim Nikolaev. The project describes a day on four V100s for a 20,000-image run. These examples show how much data curation, resolution and compute can vary. [Portrait dataset](https://gwern.net/crop#danbooru2019-portraits) · [Yang et al., supplement §§2–3](https://openaccess.thecvf.com/content/CVPR2021/supplemental/Yang_Discovering_Interpretable_Latent_CVPR_2021_supplemental.pdf) · [64 px StyleGAN examples](https://github.com/maximkm/StyleGAN-anime#examples-of-generation)

![Uncurated samples from Gwern's 2019 anime-face StyleGAN](https://gwern.net/doc/ai/nn/gan/stylegan/anime/2019-03-17-gwern-stylegan-animeface-figure02-randomsamples.jpg)

*Gwern’s Figure 2 shows randomly sampled anime faces. Compare the silhouettes, eye shapes and individual drawing styles across the grid. Its dataset and synthesis resolution differ from our experiment. [Original training write-up and figure](https://gwern.net/face)*

AniGAN takes another route. A source photograph supplies the global pose, an anime reference supplies style, and two discriminator branches learn cues from the photo and anime domains. They share shallow layers. In the authors’ ablation, removing the photo branch made local geometry more fragile. That suggests a way to borrow human face structure when there is a face to translate. For unconditional generation, our system first has to propose the pose and expression from noise. An anime-specific starting model or a sampled landmark layout can supply some of that structure. AniFaceDrawing uses a pretrained anime StyleGAN and draws structure from a sketch, with the decoder’s training data still limiting the available faces. [AniGAN, sections 3 and 4.6](https://arxiv.org/abs/2102.12593) · [AniFaceDrawing, sections 4 and 7](https://arxiv.org/abs/2306.07476)

Li et al. fine-tuned a complete FFHQ StyleGAN2 on Danbooru-Parsing for 90,000 iterations. Their translation system then encodes the layout of facial regions separately from appearance and uses the trained anime generator to draw the result. A face-region map gives the model more information about eye and hair boundaries than a few points alone. Applying this idea to unconditional generation would also require a model or sampler that proposes the region map. Our dataset has no such segmentation labels. [Li et al., §§4–5](https://www.dare.uva.nl/id/3abc357b-0eb9-4591-8ff8-8887d3d27f9b) · [Paper PDF](https://gwern.net/doc/ai/anime/danbooru/2023-li-3.pdf)

### Run the anime references at the same resolution

We generated 64 portraits per model at native 64 × 64. The compact EDM has 9.93 million parameters and uses 18 Heun steps at checkpoint 22,500. The two public GANs have 25.46 and 24.54 million generator parameters and draw a single forward pass per latent. We loaded their published weights with the original implementation. We used seed `254031` across the three runs, which draw independent model-specific inputs. The columns below simply show the first eight outputs of each group. [Author code](https://github.com/maximkm/StyleGAN-anime) · [Published checkpoints](https://huggingface.co/WideMax/StyleGAN-anime/tree/2f8d67a/weight)

![The first eight fresh samples from the compact diffusion model and two public native 64 px anime GANs](figures/external-anime-stylegan-64.png)

| Generator | Iris gaps over 20, eligible only | Squared MMD |
| --- | ---: | ---: |
| Compact EDM | 1 / 53 | 0.0082 |
| External StyleGAN | 10 / 55 | 0.0331 |
| External StyleGAN2 | 4 / 53 | 0.0232 |

The compact model had more believable drawings on this draw. The external StyleGAN2 had higher Inception manifold precision, 0.891 versus 0.781, alongside more close pairs, 176 versus 92. The held-out drawings had 21 close pairs. The eye check is a diagnostic for open, near-frontal crops. It cannot tell deliberate heterochromia from a rendering error. The external repository names Kaggle Anime Faces among its sources and provides no split ledger for these weights, so overlap with our validation set is unknown. Treat the external scores as visual context.

To repeat the anime comparison, use the linked weight release and check out source revision `72205ec3bdccae69e6347ed586fbd75a897dab40`. Run [sample_external_anime_stylegan.py](../../scripts/sample_external_anime_stylegan.py) once per GAN, supplying its architecture, checkpoint, vendor checkout, output folder and seed `254031`. Compare the resulting NPZ files and the compact EDM draw with [compare_external_anime_stylegan.py](../../scripts/compare_external_anime_stylegan.py). Its reference list comes from the [25,000-update replication](../research-results/resolution64/study/diffusion-25000-replication-review/reference-indices.csv). The [weight metadata](../research-results/resolution64/study/external-anime-stylegan-review/stylegan-provenance.json) records the file hash and RGB handling. The native draws use the author's display mean and standard deviation. Values outside the RGB range were clipped, affecting fewer than 0.04% of colour values in either GAN.

### Adapt the native 64 px anime GAN

The WideMax StyleGAN2 checkpoint contains both a generator and a discriminator trained at 64 × 64. We continue them on the screened Kaggle training split. FreezeD keeps the image-facing discriminator layers from the published checkpoint. Here that includes the RGB projection and the 64 and 32 px blocks. The remaining blocks and the final decision layer can learn which low-resolution arrangements are common in our crop distribution. The generator can adapt at all scales. [Mo, Cho and Shin, §3.1](https://arxiv.org/abs/2002.10964) · [Published code and weights](https://github.com/maximkm/StyleGAN-anime)

The real RGB pixels enter the critic on the source model's scale. For example, channel value 128 is about 0.005 after the transformation. The source's display transform reverses it. We flip real and generated crops with probability one half and use the same non-saturating losses for both networks. The R1 term penalises large changes in the critic's score around real images. [StyleGAN2 discriminator regularisation](https://arxiv.org/abs/1912.04958)

```text
real input = (RGB / 255 − 0.5) / 0.375
generator loss = softplus(−D(G(z)))
critic loss = softplus(−D(real)) + softplus(D(G(z))) + R1 on scheduled updates
```

The pilot takes 512 updates with batches of four. RMSprop uses learning rates `3e-5` for the generator and `1e-4` for the trainable discriminator layers. R1 uses `γ = 1` every 16 updates with the corresponding interval multiplier. The generator EMA uses a half-life of 512 real portrait draws. The two-step MPS check verified all **14 frozen tensors** and produced eight matched portraits. An additional check reproduced the same native outputs pixel for pixel with the published sampling command on CPU. [Transfer implementation](../../scripts/train_external_anime_transfer.py)

Compare the published model and adapted EMA with 64 shared latent vectors and identical seeded noise within the generator. Measure agreement with the local validation distribution, inspect faces and compare both critics on the same groups. The released source weights may have seen some of the Kaggle validation drawings during upstream training. A local split ledger establishes the references for this continuation. [Matched evaluation](../../scripts/evaluate_external_anime_transfer.py)

Run `python -m scripts.train_external_anime_transfer "$published_stylegan2" --vendor "$vendor" --out "$native_transfer" --reviewed-exclusions "$crop_ledger" --steps 512 --batch 4 --count 64 --seed 359041 --device mps`. Use the [combined crop ledger](../research-results/resolution64/study/diffusion-25000-adversarial-light-review/training-exclusions.csv) and the same pinned author code as above. Evaluate with `python -m scripts.evaluate_external_anime_transfer "$native_transfer" --out "$native_transfer_review" --seed 359044`.

#### The drawing style moved more than the anatomy

The run finished on the Apple GPU after 2,048 training draws from the screened set of 13,469 crops. All 14 frozen critic tensors were unchanged. The first eight matched outputs are below. The second portrait gains a more readable mouth and the fifth loses some of the nearer eye. The sixth keeps its two iris colours after adaptation. [Run checks](../research-results/resolution64/study/external-stylegan2-frozen-transfer/run-summary.json) · [GAN losses](../research-results/resolution64/study/external-stylegan2-frozen-transfer/training.csv)

![Eight screened validation portraits above eight matched native GAN draws before and after adaptation](figures/external-stylegan2-frozen-transfer.png)

| Measure | Published | Adapted |
| --- | ---: | ---: |
| Inception MMD² vs validation ↓ | 0.0329 | 0.0194 |
| Inception coverage ↑ | 0.594 | 0.719 |
| Median frontal landmark error ↓ | 0.0475 | 0.0536 |
| Large iris gaps among eligible portraits | 7 / 52 | 8 / 57 |
| Very close Inception pairs | 77 / 2,016 | 92 / 2,016 |

The same validation crops provide the reference for both models. At the 1st percentile of their own Inception distances, the validation crops have 21 close pairs. Neither generated group had an exact RGB match with a training crop. The detector's frontal error rises after adaptation and its counts depend on which portraits pass the pose and confidence screen. This small inference panel measures agreement with a frozen feature space and gives several separate checks on anatomy and variety. [Feature metrics](../research-results/resolution64/study/external-stylegan2-frozen-transfer/features.csv) · [Landmark results](../research-results/resolution64/study/external-stylegan2-frozen-transfer/anatomy.csv) · [Repetition](../research-results/resolution64/study/external-stylegan2-frozen-transfer/repetition.csv)

The matched colours and shapes changed by a median of **35.80 levels** out of 255. After averaging each 2 × 2 block, the median remained **30.82 levels**. Much of the pixel shift is visible at both sizes, including changes in palette and shading. A disjoint source review mixed 20 portraits per generator with 20 held-out drawings. The source review can respond to style as well as anatomy.

At the logit threshold of zero, the adapted critic accepts 11 of its 64 generated portraits, seven published portraits and 25 validation drawings. The published critic accepts two, six and 37, respectively. The adapted critic still separates the groups on average in this draw, and its threshold rejects many held-out drawings as well. A positive logit alone gives limited evidence about whether an eye or a mouth is drawn coherently. [Critic scores](../research-results/resolution64/study/external-stylegan2-frozen-transfer/critic-scores.csv)

In a new comparison, we drew 64 portraits from the compact EDM at 35,000 updates using seed `359051` and the 18-step CPU solver. We also drew 64 from the adapted GAN using CPU latent seed `359052` and internal noise seed `359053`. We displayed the first 24 from each, pairing by index and shuffling sides with seed `359054`. The architectures draw different characters for each pair. Several turned faces and glasses still show warping. We retain the compact EDM as the project reference.

### Isolate the starting weights

Use two copies of the complete native 64 px StyleGAN2. In one, keep the published anime generator. In the other, use the vendor's random initialisation. Both critics start from the same random weights and all of their layers can learn. The short test measures the value of starting from the existing generator over the same number of updates. A longer training comparison would answer a different question about eventual quality. [StyleGAN2-ADA transfer experiments](https://arxiv.org/abs/2006.06676) · [Training entry point](../../scripts/train_external_anime_transfer.py)

```bash
for mode in random published-generator; do
  python -m scripts.train_external_anime_transfer "$published_stylegan2" \
    --vendor "$vendor" --reviewed-exclusions "$crop_ledger" \
    --out "outputs/resolution64/study/native-stylegan2-init-${mode}-402061" \
    --initialization "$mode" --seed 402061 --steps 512 --batch 4 --count 64 --device mps
done
study=outputs/resolution64/study
python -m scripts.evaluate_external_anime_transfer "$study/native-stylegan2-init-published-generator-402061" \
  --baseline-run "$study/native-stylegan2-init-random-402061" --seed 402063 \
  --out "$study/native-stylegan2-init-review-402063"
```

The two-step Apple GPU check verified the starting critic digest and the latent, noise and validation IDs. The 512-update comparison uses 2,048 training draws per arm. Its panel can be reviewed at the same 64 px output size, with explicit checks of head turn and eye visibility.

#### The published weights give a head start

Both Apple GPU runs completed 512 updates with the same fresh critic, training crop sequence and seeds. On 64 matched latents, the random-start generator was still drawing coarse patches of colour. The published-start generator kept recognisable faces. Squared Inception MMD against the same 64 held-out crops was **0.5423** for the random start and **0.0285** for the published start. This compares how far each model gets in the same short budget. [Matched settings](../research-results/resolution64/study/external-gan-initialisation-402061/pair-settings.json) · [Feature scores](../research-results/resolution64/study/external-gan-initialisation-402061/matched-features.csv)

![Eight validation crops above the same latent inputs drawn after 512 updates by the random-start and published-start generators](figures/native-stylegan2-matched-starts.png)

The adapted faces show bright, broken marks around hair, mouths and cheeks. The critic accepts **17 of 64** published portraits and **23 of 64** after adaptation at a zero-logit cutoff. It accepts 37 of the 64 held-out drawings. Increased acceptance by this critic coincides with worse visible linework. Squared Inception MMD rises from **0.0263 to 0.0285**. The published checkpoint's data overlap with the held-out split is unknown.  · [Critic scores](../research-results/resolution64/study/external-gan-initialisation-402061/critic-scores.csv) · [Feature scores](../research-results/resolution64/study/external-gan-initialisation-402061/before-after-features.csv)

#### Keep the high-resolution decoder

We keep a fraction α of each weight change. The endpoints α = 0 and α = 1 reproduce the archived outputs pixel for pixel. In a separate arm, we keep the full change in the mapping network and earlier blocks. The 32 and 64 px synthesis blocks return to their published weights. Weight interpolation has also been studied for fine-tuned classifiers. The test here uses one generator and its adaptation. [Wortsman et al., ICML 2022](https://proceedings.mlr.press/v162/wortsman22a.html) · [Sampling code](../../scripts/sample_external_gan_blend.py)

```text
weight(α) = published weight + α × (adapted weight − published weight)
published 0.30, adapted 0.50 and α = 0.25 → weight 0.35
```

![Five 64 px outputs on the same eight latent inputs, using different fractions of the learned weight change](figures/native-stylegan2-weight-blends.png)

The fully adapted image has a median local RGB deviation of **14.24** levels. Restoring the fine blocks lowers it to **11.44**, close to the published value of **11.19**. For each image that diagnostic subtracts the mean of each 2 × 2 block from its pixels and averages the absolute residuals. It responds to fine lines and to speckles. The restored arm still differs from the source by a median **17.01** RGB levels. See how the mouth shape changes in columns 1 and 5 while the bright speckles largely disappear. [Pixel statistics](../research-results/resolution64/study/external-gan-initialisation-402061/blend-summary.csv) · [Endpoint replay](../research-results/resolution64/study/external-gan-initialisation-402061/blend-replay.json)

![Eight new latents comparing the published generator with the model that retains its fine blocks](figures/native-stylegan2-kept-fine-fresh.png)

The restored decoder prevents the most visible texture damage from the full update. The small review gives little evidence that its faces are better than the published generator's. This motivates a matched run that holds those two blocks fixed throughout adaptation.

At α = 0.25, squared Inception MMD falls from **0.0263 to 0.0230**, while feature recall falls from **0.422 to 0.344**. At α = 0.50, MMD falls to **0.0221** and recall to **0.250**. Restoring the fine blocks gives MMD **0.0273** and recall **0.234**. These 64-portrait panels show how the feature measures can move in different directions. A lower feature distance can coexist with fewer matched regions of the held-out distribution. [Five-way feature table](../research-results/resolution64/study/external-gan-initialisation-402061/blend-features.csv)

To reproduce the blend panel, run `python -m scripts.sample_external_gan_blend "$published_stylegan2" "$warm_run" --vendor "$vendor" --out "$blend_run"` on the completed published-start run. For the separately frozen training run, repeat the same published-start command with `--keep-fine-blocks` and a new output directory. The trainer checks the frozen blocks in both the live generator and its EMA.

#### Hold the fine blocks fixed throughout training

The replay uses the same fresh critic, minibatches, internal noise and **512** updates as the full adaptation. All **22** tensors in the 32 and 64 px blocks kept their published values in the live generator and EMA. The updates to the earlier blocks can still change pose, expression and texture. The median fine RGB deviation is **13.22** levels, between full adaptation's **14.24** and the **11.44** from restoring the fine blocks after training. [Matched settings](../research-results/resolution64/study/external-gan-initialisation-402061/frozen-training-checks.json) · [Pixel checks](../research-results/resolution64/study/external-gan-initialisation-402061/frozen-training-pixels.csv)

![Eight matching faces from the published weights, the full update, fine blocks frozen during training and fine blocks restored afterwards](figures/native-stylegan2-frozen-training.png)

Against the restored version it won **3**, with **10** wins for restoration and **19** ties. The same 16 latents appear in both reviews. The frozen run's MMD² is **0.0267** against the same 64 validation drawings, and its feature recall is **0.266**, compared with **0.422** for the published weights. Holding the fine weights fixed helps avoid the strongest speckle, while changes earlier in the generator can still send unfamiliar patterns to those layers.  ·  · [Feature comparison](../research-results/resolution64/study/external-gan-initialisation-402061/frozen-training-features.csv)

#### Ask the critic about one eye at a time

For 192 held-out portraits with two open, approximately frontal eyes, make two edits of each kind. Widen one eye or both, or cycle the iris colour channels with mean intensity held constant. Give the two images the same average absolute RGB change from their shared source. To do this, blend the larger edit back towards the original. If the one-eye edit changes the crop by 0.8 RGB levels on average and the two-eye edit by 1.6, keep half of the two-eye residual. This controls the edit amount while leaving the spatial distribution of the change different. [Original eye edits](../64px-training-study.md#does-the-judge-compare-the-two-eyes) · [Equalised evaluation](../../scripts/audit_external_eye_critic.py)

```text
q = min(mean(|one − original|), mean(|both − original|))
equalised edit = original + (edit − original) × q / mean(|edit − original|)
one-eye penalty = D(equalised both) − D(equalised one)
```

A positive penalty means the critic sees the one-eye edit as less plausible. We also keep its score on the unedited portrait. This setup asks whether the critic reacts differently when the same amount of change lands on one eye. It still varies the affected area and the intensity of the local change. A change in iris hue can be an intentional design. The test is limited to open, near-frontal eyes. Controlled cue changes have also been used to distinguish shape and texture cues in classifiers. [Geirhos et al., ICLR 2019](https://arxiv.org/abs/1811.12231)

![Six screened validation portraits and their equalised single-eye and two-eye edits](figures/native-stylegan2-equal-eye-edits.png)

The published critic reads the whole crop through a stack of residual blocks and returns one score per face. Its score for a portrait is independent of the other portraits in the batch. This lets us compare the eye changes while holding the rest of the portrait fixed. [Pinned critic implementation](https://github.com/maximkm/StyleGAN-anime/blob/72205ec3bdccae69e6347ed586fbd75a897dab40/models/StyleGAN2.py#L272-L315)

| Critic | One-eye widening scored lower | One-eye recolouring scored lower |
| --- | ---: | ---: |
| Published critic | 116 / 192 | 72 / 192 |
| Earlier fine-tune with frozen critic layers | 111 / 192 | 109 / 192 |
| Fresh critic after training with the random-start generator | 157 / 192 | 68 / 192 |
| Fresh critic after training with the published-start generator | 86 / 192 | 76 / 192 |

The last critic scores the one-eye widening lower in only **86 of 192** pairs. It scores the one-eye recolouring lower in **76** pairs and the two-eye recolouring lower in **116**. The critic trained with the random-start generator notices the widening cue in **157** pairs, even though that generator is still drawing colour patches at step 512. The test isolates a response to these particular edits. Read it alongside the paired portrait review when judging whether a critic's score predicts a coherent face. [Per-portrait logits](../research-results/resolution64/study/external-gan-initialisation-402061/eye-edit-scores.csv) · [Paired counts and exploratory exact tests](../research-results/resolution64/study/external-gan-initialisation-402061/eye-edit-summary.csv)

Run `scripts.audit_external_eye_critic` with the published checkpoint and pinned vendor checkout. Pass the three trained `adapted.pt` files under `--adapted`: the [earlier frozen-critic trial](#adapt-the-native-64-px-anime-gan) and the two [matched starts](#isolate-the-starting-weights). Pass the screened crop ledger and the [five additional validation exclusions](../research-results/resolution64/study/diffusion-40000-p2/excluded-references.csv) under `--reviewed-exclusions`.

### Reproduce FFHQ transfer

```bash
git clone https://github.com/NVlabs/edm.git .runtime/nvidia-edm
git -C .runtime/nvidia-edm checkout 008a4e5316c8e3bfe61a62f874bddba254295afb
curl -fL https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-ffhq-64x64-uncond-vp.pkl \
  -o .runtime/nvidia-edm/ffhq-64.pkl
for arm in decoder full attention; do
  python -m scripts.train_ffhq_edm_transfer .runtime/nvidia-edm/ffhq-64.pkl \
    --vendor .runtime/nvidia-edm --out "outputs/resolution64/study/ffhq-edm-transfer-${arm}-226501" \
    --reviewed-exclusions docs/research-results/resolution64/study/portrait-crop-audit/exclusions.csv \
    --arm "$arm" --device mps --steps 240 --batch 4 --sample-count 16 --solver-steps 40
done
```

Use `--device cuda` on a compatible CUDA runtime. The script verifies the source hash and checkout revision. The download and adapted weights are local research artifacts. NVIDIA distributes its code and checkpoint under CC BY-NC-SA 4.0. [NVIDIA license](https://github.com/NVlabs/edm#license)

For the longer full continuation, pass the 240-update full arm's `ema-parameters.pt` with `--from-adapted`. Use `--steps 960 --lr 5e-5 --seed 226504 --sample-seed 226505 --sample-count 24` and a new output directory. The optimiser restarts and the new sample seed gives a fresh matched comparison with the starting anime EMA.

## What changed with longer transfer?

The extra 960 updates improved visible structure on fresh inputs. The other counted **5** before and **13** after. In the first panel, the first column gains a cleaner eye and the fourth loses the coloured patches across the lashes. Several other columns retain warped glasses or a broken contour.

![Eight fresh noises drawn with two transfer checkpoints and the compact anime denoiser](figures/ffhq-edm-transfer-1200.png)

The third row comes from the compact anime model at 22,500 updates, using 40 Heun steps and the same seed. It is a quality reference with a different architecture, training history and device. The shared noise provides a common draw of input values. The independent mixed-source comparison at 18 steps still exposed artefacts in many compact outputs. We retain the compact anime model as the main reference.

### What survives at the same resolution?

Here are the first eight noises from seed `226505` through the original human model, its 1,200-update anime adaptation and the compact anime checkpoint at 27,500 updates. Every row draws at native **64 × 64** with 40 Heun steps. The source and compact rows were generated on CPU. The middle row comes from the recorded Apple GPU adaptation run.

![Three rows of native 64 px portraits from the same starting noises: FFHQ, FFHQ adapted on anime, and compact anime](figures/ffhq-anime-native64-matched.png)

In column five, the human model draws two eyeglass rims over a readable nose bridge. Fine-tuning keeps the broad palette and roughly the same placement of the glasses, but the bridge and lower rim break into jagged marks. The compact model draws a different character with two visible eyes. In column seven, the source has a readable head turn, while the middle row loses the near eye and much of the face. The compact model has both eyes and a readable mouth in that column. Keeping the output size fixed makes it easier to see which details come from the training domain and its learned facial structure. The architectures and training histories still differ.

To reproduce the panel, draw the original batch of 24 standard Gaussian RGB tensors on CPU with `torch.Generator().manual_seed(226505)`. Take the first eight into `draw` from the [transfer script](../../scripts/train_ffhq_edm_transfer.py), with `steps=40`. Load the source with `source_model` and the compact 27,500-update checkpoint with [`load_ema`](../../src/diffusion_checkpoints.py). Use the first eight images from the 1,200-update adaptation's `portraits.npz` for the middle row.

## What survives an eightfold reduction?

The human model shows how much facial structure fits at 64 px. An anime model can give us a closer reference because it learns the shape and placement of drawn eyes. Aaron Gokaslan's TWDNEv3 StyleGAN2 was trained to generate anime portraits at **512 × 512**. We ran Anton Paquin's ONNX conversion on CPU for 64 seeded draws with `ψ = 1`. The display converts each RGB channel from `[-1, 1]` to `[0, 255]`. It then resizes each full output to **64 × 64** with Lanczos. Each output pixel uses a neighbourhood of the original, while the relative placement of features comes from the pretrained drawing. [TWDNEv3 gallery and training notes](https://gwern.net/twdne#twdnev3) · [Checkpoint and conversion](https://gwern.net/face#twdne)

Many TWDNEv3 outputs have dark edge bars and use a wider crop than the local anime data. We compare two presentations of the very same 64 source portraits. The second takes a centred square before resizing when both opposite margins are at least four pixels deep. An edge is counted when at least 98% of its pixels have all three channels at or below 8. This rule reduces the common border without using the validation drawings to choose faces. A closer square can also remove some hair and background.

![Paired views of eight external anime portraits, with full-canvas and tighter square resizing](figures/twdne3-border-crop.png)

```bash
python -m pip install onnxruntime==1.24.4
mkdir -p .runtime/twdne3
curl -fL https://hivemind-repo.s3-us-west-2.amazonaws.com/twdne3/twdne3.onnx \
  -o .runtime/twdne3/twdne3.onnx
python -m scripts.sample_twdne3 .runtime/twdne3/twdne3.onnx \
  --out outputs/resolution64/study/twdne3-border-crop-318602 --seed 318602
```

The sampler verifies the checkpoint hash and stores the full-size draws and both processed arrays locally. This is an off-the-shelf reference. The generator's source dataset, training budget and synthesis resolution differ from ours, and overlap with Kaggle Anime Faces is unknown. Use the comparison to judge the kinds of detail that can survive at 64 px. The feature distance to our validation drawings also reflects framing, palette and dataset differences. [Standalone sampler](../../scripts/sample_twdne3.py)

### Does the 64 px stage already draw a face?

The skip architecture sums a new RGB contribution and the upsampled previous RGB image at each scale. Call the feature map at scale `s` by `hₛ` and the accumulated RGB image by `rₛ`.

```text
rₛ = toRGBₛ(hₛ) + upsample(rₛ⁄₂)
```

We exposed the first `64 × 64` sum in the published TWDNEv3 inference graph. For eight latent draws with `ψ = 1`, this RGB sum is nearly flat. Across the eight samples the median RGB standard deviation is **2.03 levels** at the intermediate stage and **74.66** for the complete output resized to 64 px. The median difference between the images is **79.68 levels**. The instrumented graph gives the exact same final pixels as the ordinary sampler on all eight draws. The next test asks whether the **feature map** `h₆₄` still contains detail that its original RGB head leaves unused. [StyleGAN2 skip generator and resolution contributions](https://arxiv.org/html/1912.04958v2#S4) · [Probe](../../scripts/probe_twdne3_prefix.py) · [Measurements](../research-results/resolution64/study/twdne3-64-prefix/measurements.csv)

![The mostly grey 64 px RGB skip and the complete TWDNEv3 drawing resized to 64 px on the same eight inputs](figures/twdne3-rgb-prefix.png)

With `onnx==1.19.1` and `onnxruntime==1.24.4`, run `python -m scripts.probe_twdne3_prefix "$twdne3_onnx" --out "$prefix_review" --seed 359056`. The model file is the same one used by the full sampler above.

### Learn a small RGB decoder from the same latent

For each latent `z`, save the teacher's features at 64 px and its finished portrait resized to 64 px. A fixed random projection `P` reduces the feature map from 512 to 64 channels. Both decoders see the same features and paired target for each `z`. The pointwise decoder computes each RGB pixel from its own features. The spatial decoder can also use the surrounding 3 × 3 neighbourhood.

```text
target(z) = resize_to_64(teacher(z))
loss = mean absolute difference(decoder(P h₆₄(z)), target(z))
```

The full teacher supplies the targets during training. Sampling uses a pruned graph that stops at `h₆₄`, followed by the learned decoder. The pruned graph retains **926 of 2,470 nodes** and reproduced the same feature tensor on three matched inputs. We hold out 64 of the 320 teacher latents to test reconstruction on unseen inputs. The training split in this pilot consists of synthetic pairs from the teacher. Its data and evaluation differ from the Kaggle adaptation pilot above. [Train the decoders](../../scripts/train_twdne3_readout.py) · [Sample with the pruned graph](../../scripts/sample_twdne3_readout.py)

#### The readout recovers layout and loses the linework

Both decoders completed **640 updates** on the Apple GPU. On 64 held-out latents, the median RGB error was **38.31** levels for the pointwise decoder and **39.14** for the spatial decoder. The extra spatial layer lowered the loss on the last logged training batch and had slightly higher held-out error. In the panel, both readouts often recover the head angle and roughly where the eyes sit. Both smear the eyelids, erase small mouths and bring different hair colours toward a similar brown. [Training log](../research-results/resolution64/study/twdne3-64-prefix/readout/training.csv) · [Held-out errors](../research-results/resolution64/study/twdne3-64-prefix/readout/validation.csv)

![A held-out teacher portrait row followed by the pointwise and spatial readouts on the same eight inputs](figures/twdne3-readout-validation.png)

A pixel-wise absolute loss tends toward the median of the possible target values when the retained features leave some detail ambiguous. The fixed projection, small decoder and loss can all contribute to the blur. The authors of *Mind the Gap in Distilling StyleGANs* examine how preserving latent directions affects teacher–student agreement. A future comparison could pass the style vectors explicitly to the decoder and test variation in eye colour and linework. The present results favour keeping the compact EDM as the native reference. [Distillation and latent directions](https://arxiv.org/abs/2208.08840)

The spatial decoder drew 64 new native portraits on the CPU in **10.87 seconds** after loading. Against the full teacher on the same fresh latent inputs, its median RGB error was **39.63**. In the fifth example, the head and eye placement survive and the glasses disappear. The new batch confirms the visual limits seen on the held-out teacher examples. [Matched fresh panel](figures/twdne3-readout-fresh.png) · [Fresh measurements](../research-results/resolution64/study/twdne3-64-prefix/readout/fresh-summary.csv)

```bash
python -m scripts.train_twdne3_readout "$twdne3_onnx" --out "$readout_run" --seed 359063 --device mps
python -m scripts.sample_twdne3_readout "$twdne3_onnx" "$readout_run/readouts.pt" \
  --out "$readout_samples" --seed 359065 --count 64
```

### Give the decoder the mapped style

In the original StyleGAN experiments, replacing styles at finer scales changed the colour scheme and small textures while preserving much of the face layout. This suggests a test for the missing colours in our small decoder. We pass the teacher's mapped style `w` to the decoder alongside `h₆₄`. [Style mixing examples from Karras et al., Figure 3](https://arxiv.org/html/1812.04948#S2.F3)

![Diagram showing individual feature maps being scaled and shifted in a FiLM layer](https://arxiv.org/html/1709.07871v2/FiLM.png)

*Figure 2 from Perez, Strub, de Vries, Dumoulin and Courville. Their network predicts a scale and a bias for each feature map. Our decoder predicts them from a StyleGAN vector. [Original diagram and formula](https://arxiv.org/html/1709.07871v2#S2.F2)*

After the first convolution, the channel value `a` at any pixel becomes `(1 + scale(w)) × a + bias(w)`. For instance, a scale of 0.2 and a bias of 0.1 change an activation of 0.5 to 0.7. Each channel has its own scale and bias, shared across all pixels. Both arms use the same 256 training latents, 64 held-out latents and 640 updates as the readout trial. Their convolution weights and initial output pixels match exactly. The style arm adds the trainable scale and bias network. The style statistics are computed on the training latents. [Training code](../../scripts/train_twdne3_readout.py)

At evaluation, we also rotate the style vectors by one position across the held-out batch, leaving the spatial features unchanged. In the central 48 × 48 crop, palette error compares locally averaged `R − G` and `B − G`. Edge error compares signed differences between adjacent luminance pixels, so drawing a strong edge in the wrong place can increase the error. [Evaluation code](../../scripts/evaluate_twdne3_style.py)

#### The style changes colour more than linework

All 640 updates finished on the Apple GPU. The spatial control reproduced every logged loss from its earlier run. Among the 64 held-out portraits, the style decoder reduced median RGB error from **39.14** to **30.81** and reduced coarse palette error from **21.28** to **17.99**. Rotating the styles raised RGB error to **47.57**. In the first column below, the matching style brings back much of the blue palette. Giving it the previous portrait's style changes the colours again while keeping the face in roughly the same position. [Training log](../research-results/resolution64/study/twdne3-style-readout/training.csv) · [Held-out metrics](../research-results/resolution64/study/twdne3-style-readout/summary.csv) · [Paired changes](../research-results/resolution64/study/twdne3-style-readout/paired-change.csv)

![The resized teacher, spatial decoder, mapped-style decoder and rotated-style decoder on the same eight inputs](figures/twdne3-style-readout.png)

The style arm has slightly lower signed edge error, alongside weaker local contrast. Median absolute neighbour differences are **18.99** luminance levels in the teacher, **8.52** with the spatial decoder and **7.14** with the style decoder. The model still blurs eyelids and mouths. A fresh CPU draw of 64 pairs from seed `359065` shows the same pattern, with RGB error falling from **39.63** to **31.20** while edge strength falls from **8.50** to **6.95**. The pruned decoder generates the new portraits without computing the full 512 px teacher. [Fresh panel](figures/twdne3-style-readout-fresh.png) · [Fresh metrics](../research-results/resolution64/study/twdne3-style-readout/fresh-summary.csv)

The style vector improves colour matching. The visual comparison gives little evidence of a gain in anatomy or linework.

```bash
python -m scripts.train_twdne3_readout "$twdne3_onnx" --style --out "$style_run" --seed 359063 --device mps
python -m scripts.evaluate_twdne3_style "$style_run/validation-portraits.npz" --out "$style_review" --seed 359067
python -m scripts.sample_twdne3_readout "$twdne3_onnx" "$style_run/readouts.pt" \
  --decoder style --out "$style_samples" --seed 359065 --count 64
```

### Train on signed edges

Sharp lines can still be in the wrong place. Look at the grout between the roof tiles in the super-resolution examples below. A crisp but bent line changes the shape. Ma et al. supervise image gradients to help preserve structures like these. We test their general idea on paired anime portraits at native 64 × 64. [Ma et al., Figure 1 and section 3](https://arxiv.org/html/2003.13081#S1.F1)

| Reference | ESRGAN | SPSR |
| --- | --- | --- |
| ![Sharp roof-tile reference](https://arxiv.org/html/2003.13081v1/src/head_HR.png) | ![Generated roof tile edges with local bends](https://arxiv.org/html/2003.13081v1/src/head_ESRGAN.png) | ![Generated roof tiles with gradient guidance](https://arxiv.org/html/2003.13081v1/src/head_SPSR.png) |

*Three panels from Figure 1 by Ma, Rao, Cheng, Chen, Lu and Zhou. The full comparison includes six panels. [Original figure](https://arxiv.org/html/2003.13081#S1.F1)*

At an eyelid, suppose the reference luminance drops from 0.60 to 0.30. Its signed change is −0.30. If the decoder goes from 0.30 to 0.60, the change is +0.30 and the error is 0.60, even though both edges are equally strong. We compute these differences horizontally and vertically on the centre crop. `g` is the signed reference difference and `ĝ` is the prediction. [Loss implementation](../../scripts/train_twdne3_readout.py)

```text
edge weight(g) = 1 + 3 × |g| / (|g| + 0.15)
edge error = weighted mean of |ĝ − g|, averaged across both directions
training objective = RGB mean absolute error + 2 × edge error
```

Both arms start from the same mapped-style checkpoint and use the same 256 training latents and fresh batch order. Each continues for 512 updates with a new AdamW optimizer. The control uses only RGB error. We measure edge agreement and contrast on 64 held-out latents and a separate 64-latent draw. For the strong-edge check, reference differences of at least 30 luminance levels select the positions to score. The prediction earns positive contrast when its edge points in the same direction. [Metrics implementation](../../scripts/evaluate_twdne3_style.py)

#### The stronger edges follow the reference more often

The rendered starting point matches the earlier style decoder pixel for pixel on all 64 held-out latents. After 512 updates, the contour loss lowers signed edge error in **55 of 64** held-out pairs and **59 of 64** fresh pairs. On strong reference edges, the median aligned contrast rises from **9.92** to **14.42** luminance levels on held-out images and from **9.54** to **14.25** on fresh draws. The teacher's corresponding reference medians are **58.71** and **56.86**. Colour matching weakens somewhat. These comparisons use synthetic pairs from the frozen teacher. [Training](../research-results/resolution64/study/twdne3-contour-readout/training.csv) · [Held-out metrics](../research-results/resolution64/study/twdne3-contour-readout/summary.csv) · [Fresh metrics](../research-results/resolution64/study/twdne3-contour-readout/fresh-summary.csv) · [Per-pair direction of change](../research-results/resolution64/study/twdne3-contour-readout/paired-effects.csv)

![A fresh matched draw showing the resized teacher and initial decoder above the RGB and contour continuations](figures/twdne3-contour-readout-fresh.png)

In the fresh panel, the bottom row gives the sixth portrait a clearer upper eyelid. The fifth still loses the teacher's eyeglass rims. The compact EDM remains the reference for unconditional generation on the Kaggle split.

```bash
python -m scripts.train_twdne3_readout "$twdne3_onnx" --style --from-readout "$style_run/readouts.pt" \
  --edge-weight 2 --steps 512 --seed 359063 --device mps --out "$contour_run"
python -m scripts.evaluate_twdne3_style "$contour_run/validation-portraits.npz" \
  --contours --seed 359071 --out "$contour_review"
```

The fresh drawing uses `sample_twdne3_readout` with seed `359065`, count 64 and the same continuation weights, selecting `--decoder rgb-control` or `--decoder style`. The teacher comparison uses the original `sample_twdne3` with the same seed and `ψ = 1`.

### Compare the full reference at 64 px

![The first eight draws per generator at 64 px, with paired views in the last two rows](figures/twdne3-external-benchmark.png)

The crop changed 53 of the 64 source portraits. Each judged whether the primary face read as a coherent drawing. They allowed stylistic variation, winks and visible borders. The frames in the untrimmed row may still hint at the source, and the 12 of 12 scores describe a small draw. There were no real drawings in the review.

On 64 held-out Kaggle drawings, squared Inception MMD was **0.1251** for the full-frame TWDNEv3 images and **0.0371** for the same faces after cropping. Only the framing changed. The compact EDM reached **0.0087** on this reference. The 64-image cropped set had **16** close feature pairs, compared with **21** in validation and **66** for the compact model. The training-neighbour screen found zero exact or close-hash matches for any arm. That screen only covers recognisable copies under those representations. [Feature distances](../research-results/resolution64/study/twdne3-benchmark-318603/features.csv) · [Close-pair counts](../research-results/resolution64/study/twdne3-benchmark-318603/repetition.csv) · [Training-neighbour counts](../research-results/resolution64/study/twdne3-benchmark-318603/training-neighbour-summary.csv)

The eye-colour check passed its eligibility criteria on just 21 of the 64 cropped teacher draws, versus 53 compact draws and 50 held-out drawings. Its criteria require two visible eyes at a roughly frontal angle, as estimated by the landmark detector. Two of the 21 eligible teacher faces had large iris-colour gaps. The lower eligibility means the check tells us much less about the teacher's eyes across its full range of poses. [Eye counts](../research-results/resolution64/study/twdne3-benchmark-318603/eye-summary.csv)

To repeat the benchmark, sample 64 portraits from the 30,000-update compact EMA with seed `318601` and 18 Heun steps. Use the saved `254031` draws from the two native StyleGANs above. Pass the TWDNEv3 arrays with `--twdne3` and `--twdne3-cropped`, the same `--reference-indices` as the native comparison and `--seed 318603`. [Benchmark script](../../scripts/compare_external_anime_stylegan.py) · [Executed evaluation notebook](../../notebooks/03_evaluation_and_error_analysis.ipynb)

### Give the visible face more of the frame

The border rule treats the canvas symmetrically. A subject drawn lower down can still occupy a small area of the 64 px result. We detect the face and the eye corners on the original **512 px** image, while thin lines are still visible. From the screened training split, we get the 10th and 90th percentiles of the eye midpoint and the distance between the eye centres, all divided by the crop width. The **13,446** valid training geometries put the eye midpoint at roughly **47–53% across** and **37–43% down** the canvas. The eye centres are **36–43%** of a crop width apart. [Anime face detector and weights](https://github.com/hysts/anime-face-detector) · [Fitted ranges](../research-results/resolution64/study/twdne3-learned-crop-402071/geometry.json)

```text
eye fraction = original eye-centre distance / crop side
target fraction = clamp(eye fraction, training 10th percentile, training 90th percentile)
new crop side = original eye-centre distance / target fraction
crop origin = original eye midpoint − target eye midpoint fraction × new crop side
```

For example, eye centres 128 px apart in a 512 px crop have fraction 0.25. Clamping to the lower training limit, 0.361, gives a crop side of about 355 px before the boundary checks. The new square stays inside the image and includes the detected face box. Its position changes without rotating the head or moving an individual feature. When more than one detection clears the confidence cutoff, we keep the border crop and record the case. [Framing code](../../scripts/align_twdne3_crops.py)

![Eight matched 64 px TWDNEv3 outputs with a border crop and a landmark-based crop](figures/twdne3-learned-crop.png)

The procedure reframed **59 of 64** source portraits from seed `318602` and **62 of 64** from the new seed `402071`. The other cases had multiple detections above the cutoff. Both reviewed sets used identical underlying portraits in each pair. The learned crop won **37 of 48** judgments in the original draw and **28 of 32** on the replication. The border crop won four and two, respectively. Seven original and two replication decisions were ties. [Crop decisions](../research-results/resolution64/study/twdne3-learned-crop-402071/original-crops.csv)

![Eight matched pairs from the fresh source draw with the same crop rules](figures/twdne3-learned-crop-fresh.png)

| Source draw | Border crop MMD² | Learned crop MMD² | Border coverage | Learned coverage |
| --- | ---: | ---: | ---: | ---: |
| `318602` | 0.0371 | 0.0147 | 0.250 | 0.609 |
| `402071` | 0.0385 | 0.0185 | 0.250 | 0.703 |

Only the framing changes between the columns. The 30,000-update compact EDM reaches **0.0087** on the same held-out reference. More TWDNEv3 portraits pass the 64 px detector's open-eye screen after reframing, from **21 to 39** on the original draw and **25 to 46** on the replication. This detector uses a fixed face box on the 64 px crops, so better framing alone can raise eligibility. Pair four in the fresh panel shows two visible faces and keeps the original crop. In other pairs, a tighter square can remove some hair or accessories. [Original features](../research-results/resolution64/study/twdne3-learned-crop-402071/original-features.csv) · [Replication features](../research-results/resolution64/study/twdne3-learned-crop-402071/fresh-features.csv) · [Eye-screen counts](../research-results/resolution64/study/twdne3-learned-crop-402071/fresh-eyes.csv)

Use `anime-face-detector==0.1.0` with the source weights below, then run the same TWDNEv3 sampler twice with seeds `318602` and `402071`. The alignment script verifies the two detector hashes. Its ratios come only from the screened training split.

```bash
study=outputs/resolution64/study
detector="$study/landmark-detector-external"
mkdir -p "$detector"
python -m pip install anime-face-detector==0.1.0
curl -fL https://huggingface.co/hysts/anime-face-detector-yolov3/resolve/afdd4226a79ae8bb81f334dbcffd34f8cc000c38/model.safetensors \
  -o "$detector/yolov3.safetensors"
curl -fL https://huggingface.co/hysts/anime-face-detector-hrnetv2/resolve/9b3435248b26aeb82e2a8578fe9d86d5d57158af/model.safetensors \
  -o "$detector/model.safetensors"
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m scripts.align_twdne3_crops "$native_draws" \
  --detector "$detector" --device mps --out "$aligned" \
  --reviewed-exclusions docs/research-results/resolution64/study/diffusion-25000-adversarial-light-review/training-exclusions.csv
```

In the earlier benchmark command, add `--twdne3-aligned "$aligned/portraits.npz"`. Evaluate the two crop types with the same source seed and the same held-out list. Each comparison uses [these 64 validation crops](../research-results/resolution64/study/diffusion-25000-replication-review/reference-indices.csv).

### Start from the colours of a larger anime portrait

Can the compact model redraw an anime face if a stronger generator places the main shapes first? The [FFHQ portrait starts](#start-the-anime-denoiser-from-a-synthetic-portrait) used human photographs generated by a different model. This test starts with synthetic anime instead. We shrink a source portrait to 16 × 16 by averaging each 4 × 4 block, then enlarge it to 64 × 64 by bilinear interpolation. At that size the guide carries approximate face proportions and colour regions. Individual eyelashes and thin eye outlines are much weaker. Adding noise before denoising follows the starting idea of SDEdit. [Meng et al., original explanation](https://sde-image-editing.github.io/#introducing-sdedit-a-powerful-image-synthesis-and-editing-technique)

![The authors of SDEdit illustrate synthesis from an input after adding noise](https://sde-image-editing.github.io/images/sde_stroke_generation.jpg)

```text
coarse guide = enlarge(average each 4 × 4 block of the source portrait)
start input  = coarse guide + σ × ε       with ε drawn from standard Gaussian noise
```

There are 24 new TWDNEv3 portraits, seed `327601`. For each draw, the 32,500-update EMA uses the same Gaussian noise, seed `327602`, and 18 Heun steps. The controls start from pure noise at the usual `σ = 80` and at the guide's lower start level. A third run adds the full portrait at that lower level. The fourth uses the coarse guide. That separates the effect of a shorter noise schedule from the information in the portrait and its fine lines.

![Eight TWDNEv3 sources and four matched sampling routes at a start level of 1.5 for the short schedules](figures/twdne3-portrait-start-15.png)

At `σ = 1.5`, the full and coarse guides preserved broad colour much more closely than ordinary sampling. Mean absolute colour error after averaging 8 × 8 blocks was **10.04** levels for the full guide, **11.76** for the coarse guide and **68.00** for ordinary EDM. The faces tell a different story. Several coarse outputs have a mouth or one eye made of a smudge, and the landmark detector only found three valid source–output matches out of 24. That noise level lets our compact model keep broad colours while losing the anatomy we wanted to borrow.

Dropping the start level to `σ = 0.35` brings average coarse colour error down to **5.11** with the coarse guide, while the detector finds **zero** valid source–output matches for that arm. The lowest row visibly leaves the eyelids and mouths soft. Starting from the full portrait at 0.35 leaves more of the eye structure intact. Those full-guide outputs differ from their sources by an average of **10.02** intensity levels over all RGB values. The resulting faces closely resemble the pretrained inputs. They supply little evidence that our model can create the missing facial details from a coarse guide. [Low-noise measurements](../research-results/resolution64/study/twdne3-portrait-start-327602/noise-0.35/source-and-anatomy.csv) · [Pixel differences](../research-results/resolution64/study/twdne3-portrait-start-327602/noise-0.35/rgb-changes.csv)

![The same sources and controls at a noise level of 0.35, with the coarse results in the bottom row](figures/twdne3-portrait-start-035.png)

Reproduce with [the portrait-start sampler](../../scripts/compare_anime_portrait_starts.py) on the cropped array at seed `327601`, using `--coarse-guide-size 16 --sigmas 1.5 .35 --seed 327602 --steps 18 --device cpu`.

### Could a larger anime generator teach the small one?

Content-Aware GAN Compression matches teacher and student features in foreground regions, including in StyleGAN2 experiments on FFHQ. The noise inputs of our GAN reference and compact denoiser have different shapes. Our ablation uses the pretrained generator's portraits as a small part of the denoising batch. Both arms share the training budget, source checkpoint and real validation split. [Liu et al., §3.2 and Figure 3](https://openaccess.thecvf.com/content/CVPR2021/papers/Liu_Content-Aware_GAN_Compression_CVPR_2021_paper.pdf)

```text
student loss = (1 − λ) × loss on real crops + λ × loss on teacher crops
```

For example, `λ = 1/12` gives the teacher one of every 12 slots in a batch. Its poses and clean lines might help. Its framing, repeated styles or artefacts could also transfer. Our pilot keeps the original drawings as the majority at every update. Work on successive generations of synthetic data motivates continuing to check the diversity of the student. Those studies test different learning problems from this one-time mix. [Kazdan et al., ICML 2025](https://proceedings.mlr.press/v267/kazdan25a.html)

#### A fixed-budget mixture

A landmark detector estimates pose and face structure in each square crop. The screen keeps valid layouts with mean landmark confidence of at least 0.5 whose shape error falls within the 99th percentile for that pose bin in the annotated real training set. It also removes exact repeats from the synthetic pool. The rule accommodates turns and can reject good drawings when a landmark is hard to see. [Screen](../../scripts/screen_synthetic_anime_portraits.py) · [Decisions](../research-results/resolution64/study/twdne3-training-pool-325601/screen.csv)

The screen retained **277 of 512** crops. The retained pool contains **163** estimated near-frontal faces and **114** estimated turns. The detector retained about 54% of left turns and 38% of right turns under its own pose estimates. That imbalance is worth tracking when comparing head poses in the outputs. [Pose counts](../research-results/resolution64/study/twdne3-training-pool-325601/pose-counts.csv)

![A seeded sample of the retained synthetic training portraits](figures/twdne3-screened-training.png)

The real-only control and mixture start from the same 30,000-update EMA. Both take 512 updates with 12 portraits each and the same optimiser settings, real draw, flip, dropout and EDM noise streams. The mixture replaces the last real slot with a synthetic draw from a separate random stream. The control reuses the ordinary continuation from the [Haar study](07-diffusion-models.md#make-fine-drawing-errors-count-during-training). The review checks whether coherent faces stay diverse and measures geometry with a second landmark network that takes no part in screening.

```bash
study=outputs/resolution64/study
pool="$study/twdne3-training-pool-325601"
ledger=docs/research-results/resolution64/study/diffusion-25000-adversarial-light-review/training-exclusions.csv
python -m scripts.sample_twdne3 .runtime/twdne3/twdne3.onnx \
  --out "$pool" --seed 325601 --count 512 --omit-native
python -m scripts.screen_synthetic_anime_portraits "$pool/cropped-portraits.npz" \
  --reviewed-exclusions "$ledger" --out "$pool/screened"
python -m scripts.train_anime_diffusion --out "$study/diffusion-30000-synthetic-325601" \
  --from-ema "$study/diffusion-edm-base64-seed31/ema-030000.pt" \
  --steps 512 --interval 256 --batch 12 --lr 1e-4 --warmup 40 \
  --ema-halflife-kimg 5 --ema-rampup .15 --seed 310041 --device mps --precision bf16 \
  --reviewed-exclusions "$ledger" --synthetic-portraits "$pool/screened/screened-portraits.npz" \
  --synthetic-per-batch 1
```

#### What the small mixture changed

The mixture and control finished 512 updates. Their saved real-sampling, CPU and device random states match. Each arm drew 64 faces with seed `325603` and 18 Heun steps. The median absolute change between matched outputs was **5.70** levels on a 0–255 RGB scale. [Training stream check](../research-results/resolution64/study/twdne3-training-pool-325601/mixed-trial/matched-streams.json) · [Pixel changes](../research-results/resolution64/study/twdne3-training-pool-325601/mixed-trial/paired-rgb.csv)

![The same eight inputs through the real-only and mixed-data continuations, with held-out references above](figures/twdne3-mixed-training.png)

| Setting | Inception MMD² ↓ | Coverage ↑ | Close feature pairs | Near-frontal shape error ↓ | Second probe shape error ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out drawings | | | 21 | 0.0387 | 0.0264 |
| Real-only continuation | 0.0071 | 0.891 | 122 | 0.0573 | 0.0334 |
| Mixed-data continuation | 0.0088 | 0.781 | 104 | 0.0521 | 0.0333 |

They tied the rest of their comparisons. The first landmark model showed lower median shape error with the mixture on a smaller set of eligible frontal crops. The second probe showed almost no change.

The mixture leaves a few changes in local linework and a smaller number of very close pairs. It also covers fewer held-out examples in feature space. We keep the real-data run as the reference for this pilot. [Features](../research-results/resolution64/study/twdne3-training-pool-325601/mixed-trial/features.csv)

#### Put the synthetic portrait in the noisiest slot

An eye seen through heavy noise mainly contributes to the layout of the face. At lighter noise its outline and lashes become easier to see. The next trial concentrates synthetic examples at higher noise. The authors of eDiff-I demonstrate how changing a prompt earlier or later in sampling affects the resulting image. We use that division as a hypothesis for distributing training examples in a single unconditional denoiser. [Original paper, §4 and Figure 4](https://arxiv.org/html/2211.01324#S1.F4)

![eDiff-I shows how switching a prompt at different denoising stages changes the image](https://arxiv.org/html/2211.01324v5/prompt_switching_fig.png)

Both mixture runs use the same pool of 277 synthetic portraits and one synthetic draw per 12-image batch. Before replacement, the real indices, flips, noise and synthetic picks follow the same random streams. The new run places the synthetic draw in the slot with the largest sampled σ. The fixed-slot run always uses the last slot. Let `F(s)` be the chance that one training noise draw is at or below `s`. Then the chance that the largest of 12 draws is at or below `s` is `F(s)¹²`, because all 12 draws must be at or below `s`.

![Empirical cumulative distribution of training noise on the synthetic portrait with the two slot rules](figures/twdne3-training-noise-routing.png)

Replaying the 512 draws reaches the saved control RNG state exactly. The synthetic slot's median σ moves from **0.29** to **1.94**. It reaches at least `σ = 1` in **443 of 512** updates with routing and **72 of 512** with the fixed slot. The lowest noisiest-slot value was **0.37**, since the rule uses a rank within each batch. Each arm still gets exactly 512 synthetic draws. [Per-update noise levels](../research-results/resolution64/study/twdne3-training-pool-325601/noise-routing/training-noise.csv)

To run this arm, use the fixed-budget training command above with a fresh output directory and `--synthetic-high-noise`. Run [the noise audit](../../scripts/audit_synthetic_noise_routing.py) on the real-only `latest.pt`. Compare the resulting EMA with the real-only arm using `--compare-synthetic-mix`, and with the fixed-slot mixture using `--compare-synthetic-noise-routing`. [Comparison script](../../scripts/compare_anime_diffusion_checkpoints.py)

After 256 updates, the saved grids give 64 matched draws per arm at the fixed training preview seed `1234`. Relative to the real-only run, median RGB change was **4.42** levels for the fixed-slot mixture and **26.34** for the noisiest-slot mixture. Averaging each 8 × 8 block first gives **2.85** and **18.69**, respectively, so the changes extend beyond thin lines. The median absolute change of the estimated horizontal pose proxy was **0.005** and **0.065**. It measures displacement of facial landmarks in normalised eye coordinates, with no conversion to degrees. [Midpoint measurements](../research-results/resolution64/study/twdne3-training-pool-325601/noise-routing/step-256.csv)

![Same eight preview inputs after 256 updates, with the two synthetic placement rules below the real-data run](figures/twdne3-noisiest-slot-step-256.png)

In the bottom row, the fifth portrait changes its tilt and colour. The fourth retains a turned head with a less readable eye. These preview seeds show how strongly the placement changes the compositions.

#### Concentrating the synthetic draws made the faces worse

All three runs finished 512 updates. The two mixtures ended with identical synthetic RNG states, and all three runs ended with identical real, CPU and device RNG states. We drew 64 faces per arm from seed `325603` with 18 Heun steps. Every row below uses the same held-out drawings in the same order. [Matched stream check](../research-results/resolution64/study/twdne3-training-pool-325601/noise-routing/matched-streams.json) · [Validation ledger](../research-results/resolution64/study/twdne3-training-pool-325601/noise-routing/real-only-review/reference-indices.csv)

| Training data | Inception MMD² ↓ | Precision ↑ | Coverage ↑ | Frontal landmarks passing the screen |
| --- | ---: | ---: | ---: | ---: |
| Real only | 0.0071 | 0.844 | 0.891 | 59 / 64 |
| Fixed-slot mixture | 0.0088 | 0.844 | 0.781 | 52 / 64 |
| Noisiest-slot mixture | 0.0365 | 0.406 | 0.391 | 24 / 64 |

![Held-out drawings and eight matched portraits from real-only training and the noisiest-slot mixture](figures/twdne3-noisiest-slot-512.png)

The noisiest-slot portraits often lose an eye in the hair or smear the mouth into the chin. The two landmark models also found a higher median frontal geometry error for the noisiest-slot run. The noisiest-slot batch had just eight close feature pairs. Its much lower precision and coverage put that count in context. We keep the real-data control.

#### Switch denoisers partway through sampling

We tested whether the real-only model could repair those faces if it handled the final part of the draw. At each denoiser call on a 24-image prefix of the same input batch, the sampler used this rule.

```text
Use the routed EMA where σ ≥ 1.
Use the real-only EMA where σ < 1.
```

To repeat it, set the real-only EMA as the sampler checkpoint, use the routed EMA as `--guide`, and pass `--guidance 0 --guidance-interval 1 inf --seed 325603 --count 24 --steps 18 --device cpu`. The zero guidance weight selects the guide's prediction inside the interval. The sampling code currently evaluates both networks inside that interval. Each route uses the same number of Heun steps. [Sampler](../../scripts/sample_anime_diffusion.py) · [Review script](../../scripts/review_anime_noise_handoff.py)

![The same eight starts, with both handoff orders in the last two rows](figures/twdne3-two-stage-denoising.png)

The switch changes a median of **2.04 RGB levels** relative to running the routed model throughout. The problematic placements and missing features were already visible in the routed draw and persisted through the real-only finishing steps.

Swapping the checkpoint and guide gives the real-only model the early part of the draw. On the same 24 inputs, the reverse switch changes a median of **1.12 RGB levels** relative to using real-only weights at every step. Both retain **23** eligible frontal faces and one other-angle face. Together the two switches show that the model used at `σ ≥ 1` determines most of the visible changes in this test. Swapping the finishing model at `σ < 1` left the face layout largely intact.

#### Keep the same teacher faces and change their framing

The crop study found that the same TWDNEv3 faces came closer to the Kaggle feature distribution when the framing used landmarks. Test whether that transfers to the native denoiser by mixing in the same teacher identities with either crop. A new source seed, `402081`, produced 256 portraits. The high-resolution crop changed 240. The 64 px landmark screen accepted 234 of the reframed and unchanged outputs. Keeping the intersection of changed crops and accepted faces gives **232** source indices. The same indices and order supply both teacher pools. [Selection ledger](../research-results/resolution64/study/twdne3-crop-teacher-402081/source-indices.csv) · [Pool checks](../research-results/resolution64/study/twdne3-crop-teacher-402081/pool.json)

![Sixteen selected teacher faces with the border crop and the landmark crop in alternating rows](figures/twdne3-teacher-matched-crops.png)

Each continuation starts from the compact 40,000-update EMA and uses 512 updates of 16 portraits. The real-data control uses the sampled crops throughout. Each teacher arm replaces the last real slot with one synthetic crop, so the teacher contributes 512 of 8,192 draws. The two mixtures use the same teacher seed and index sequence. One uses the border version of each portrait and one uses the landmark version. Keep the validation reference and paired starting noises fixed at review time. The teacher generator is held fixed in the sense used by distillation work. Here the student learns from rendered RGB crops by denoising them. [Content-Aware GAN Compression](https://openaccess.thecvf.com/content/CVPR2021/html/Liu_Content-Aware_GAN_Compression_CVPR_2021_paper.html)

```bash
python -m scripts.train_anime_diffusion --from-ema "$base_40000" --out "$run" \
  --steps 512 --interval 256 --batch 16 --lr 1e-4 --warmup 64 \
  --ema-halflife-kimg 8 --ema-rampup .15 --seed 402083 --device mps --precision bf16 \
  --reviewed-exclusions "$ledger"
```

For the mixture arms, add `--synthetic-per-batch 1 --synthetic-portraits "$teacher_crops"`. Build each teacher array by applying the [recorded indices](../research-results/resolution64/study/twdne3-crop-teacher-402081/source-indices.csv) to the matching 64 px outputs from seed `402081`. A second visual review at a common eye scale examines facial structure with framing held closer. Limit that check to comparable, confidently detected faces and retain the full unfiltered panel for review across views. Eye alignment serves as a viewing aid. A wink or a turn can leave the two eyes different.

It keeps indices with confident near-frontal eye landmarks in every arm and an eye-span ratio of at most 1.2 across arms. It rotates and scales each portrait for display so the eye centres are 24 px apart. The part of the canvas without source pixels in any arm becomes the same grey mask in all arms. The panel preserves colour and keeps the two eyes as drawn. Its eligibility table shows how many indices this narrower review covers.

The [earlier eight-column crop grid](figures/twdne3-learned-crop-fresh.png) shows what to look for. In column 3, the open eye, closed eyelid and open mouth are easier to read in the lower row. Column 4 still contains two faces. Both crop methods kept the same framing for this example. These observations describe the teacher inputs.

For the student review, draw 64 portraits per arm with 18 Heun steps. The three arms start every index $i$ at the same $x_{0,i}=\sigma_{\max}z_i$, where $z_i$ is the noise drawn from seed `402084`. From these matched starts, select 24 indices using `numpy.random.default_rng(402088).permutation(64)[:24]`. Shuffle the A and B sides separately for each comparison and use the same 24 indices throughout. Review visible eyelid and iris placement, the clarity of the mouth and whether the features agree with the head turn. A coherent wink and a partially covered eye are valid. Use a tie when both versions are equally convincing or the changes are too small to judge. Karras et al. show paired visual examples when studying the effect of guidance weight. The side-hidden anatomy review here is specific to the teacher-crop experiment. [Autoguidance, Figure 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/5ee7ed60a7e8169012224dec5fe0d27f-Paper-Conference.pdf#page=7)

The three checkpoints finished all 512 updates. Their real-image sampler, CPU and MPS random states agree at the end. The two mixture checkpoints also agree on the teacher sampler state. [Random-state checks](../research-results/resolution64/study/twdne3-crop-teacher-402081/student-review/matched-streams.json) · [Review indices](../research-results/resolution64/study/twdne3-crop-teacher-402081/student-review/indices.csv)

![First eight matched starts with real-only, border-crop and landmark-crop students](figures/twdne3-crop-student-matched-draws.png)

| Student training set | Feature MMD² ↓ | Feature coverage ↑ | Frontal shape error ↓ | Median pixel change from real-only |
| --- | ---: | ---: | ---: | ---: |
| Real only | 0.00536 | 0.844 | 0.0509 | 0.00 |
| One border crop per batch | 0.00453 | 0.766 | 0.0470 | 3.58 |
| One landmark crop per batch | 0.00559 | 0.813 | 0.0483 | 2.85 |

The measurements use 64 matched starts and the same screened validation reference. Pixel changes are mean absolute RGB differences per portrait on the 0–255 scale, then summarised by their median. Both mixtures give a small drop in frontal shape error. The border mixture gives the lowest MMD² and the lowest coverage. Among 55 pairs jointly eligible for the eye checks, the landmark mixture removes one iris-colour flag and two aperture flags relative to the real-only control. A second landmark model estimates nearly the same frontal error for the two mixtures. [Border metrics](../research-results/resolution64/study/twdne3-crop-teacher-402081/student-review/real-border/features.csv) · [Landmark metrics](../research-results/resolution64/study/twdne3-crop-teacher-402081/student-review/real-learned/features.csv) · [Eye crossings](../research-results/resolution64/study/twdne3-crop-teacher-402081/student-review/real-learned/eye-crossings.csv) · [Second probe](../research-results/resolution64/study/twdne3-crop-teacher-402081/student-review/real-learned/probe-anatomy.csv) · [Pixel differences](../research-results/resolution64/study/twdne3-crop-teacher-402081/student-review/paired-rgb.csv)

The eye under the hair and the mouth are easier to read together. The real-only version tied the landmark version on the same start. The [common-scale panel](figures/twdne3-real-learned-eye-scale.png) uses 24 of the 51 jointly eligible starts and also shows small differences in most examples. This continuation gives one case of better anatomy than the border mixture and no demonstrated gain over the control. We retain real-only training for the native model.  ·  ·  · [Common-scale ledger](../research-results/resolution64/study/twdne3-crop-teacher-402081/student-review/common-eye-scale.csv)

To reproduce the tables, compare each mixture draw with the real-only draw using `scripts.compare_anime_diffusion_checkpoints` with `--compare-synthetic-mix --seed 402086 --features --lowpass-layout` and the same validation exclusions. For the side-hidden panels, reuse the selected indices and use side seeds `402089` for real versus landmark and `402090` for border versus landmark. The real versus border panel uses the state of the index generator after drawing the permutation.

### Redraw at a higher resolution

A 64 px portrait can have a useful pose and still have an ambiguous eye. SDEdit starts from a rough image, adds noise, then uses a pretrained denoiser to draw a more plausible result. Here the compact EDM makes the starting portrait and a frozen anime diffusion model redraws it at 1,024 px. We compare the results after returning to 64 px, where the original eye needs to read clearly. [Meng et al., SDEdit](https://arxiv.org/abs/2108.01073) · [Original process illustration](https://sde-image-editing.github.io/images/teaser.jpg)

![The SDEdit authors illustrate rough inputs, noisy starts and denoised outputs](https://sde-image-editing.github.io/images/teaser.jpg)

Let $u$ be the enlarged portrait and $E$ the frozen image encoder in the larger model. With the Euler scheduler, the noisy starting latent is $z_\sigma=E(u)+\sigma\epsilon$, where $\epsilon\sim\mathcal N(0,I)$. Edit strength selects the starting step. With a 24-step schedule, `0.25` uses the last six steps and `0.45` uses the last ten. The stronger edit begins at a higher noise level, so it has more freedom to change the gaze, hair or expression. The experiment holds the prompt and the CPU seed fixed for each portrait. [Diffusers Euler scheduler](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/schedulers/scheduling_euler_discrete.py) · [SDXL image-to-image pipeline](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_img2img.py)

The diagnostic input is portrait 35 from the guided 37,500-update draw. It tests whether the eyelids and irises can read more clearly while the head stays turned. The resize control goes from 64 to 1,024 px by bicubic interpolation and returns by Lanczos resampling, using the same image sizes as the redraw. The pretrained model is [Animagine XL 4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0/tree/2b7c1b397761bf5bd3cc42e5b39ec99314a75a96) at the linked revision. Keep this diagnostic separate from reviews on randomly selected inputs.

![Three native portraits with unequal-looking eyes, numbered 35, 21 and 34 from left to right](figures/animagine-xl-4-native-eye-diagnostics.png)

The landmark detector estimates eye spans of **12.13 px** and **7.98 px** for portrait 35. Its yaw proxy is **0.237**, outside the near-frontal gate of $|y|\leq0.2$. That proxy is the signed nose displacement from the cheek midpoint divided by cheek width in eye-aligned coordinates. It gives a clue about the turn. A smaller eye on the farther side can be consistent with perspective.

The same check divides the lid opening by the corner-to-corner width for each eye. If those aperture ratios are $a_L$ and $a_R$, the gap is $|\log(a_L/a_R)|$. Portrait 21 gets a gap of **1.38**, the largest among the 38 eligible portraits in the 50-image grid. Its narrow lid reads as a wink. The detector includes it even with a minimum aperture of 0.15. Four of the 50 jointly visible near-frontal reference portraits also cross the 0.5 gap threshold. Review expressions and head angle before assigning a defect. The readings use the same [eye gate](../../scripts/audit_anime_diffusion_eyes.py) and the 64 previously screened validation indices. [Eye readings](../research-results/resolution64/study/animagine-xl-4-diagnostic-402101/eye-readings.csv) · [Reference ledger](../research-results/resolution64/study/animagine-xl-4-diagnostic-402101/reference-indices.csv)

Use Diffusers `0.35.2`, Transformers `4.56.2` and Accelerate `1.10.1` in an optional environment. Download the model index and the scheduler, tokenizer, text encoder, U-Net and VAE components from the linked snapshot. Use the component SafeTensors weights. The [pilot script](../../scripts/refine_anime_img2img.py) reads the snapshot locally.

```bash
python -m scripts.refine_anime_img2img "$guided_portraits" \
  --weights "$animagine_snapshot" --out "$pilot_output" \
  --indices 34 --strength .25 .45 --seed 402101 --device mps
```

#### Check what compression changes

Latent diffusion separates image compression from denoising. The Animagine encoder represents a 1,024 px image with a $4\times128\times128$ latent. For the compression control, sample $z$ from the encoder with the same seed as the redraw, multiply by the configured scale $c=0.13025$, and decode using the inverse scale. This bypasses the denoiser and keeps the resize and VAE stages. [Rombach et al., §3.1 and Figure 2](https://openaccess.thecvf.com/content/CVPR2022/papers/Rombach_High-Resolution_Image_Synthesis_With_Latent_Diffusion_Models_CVPR_2022_paper.pdf)

![Each column shows an original native portrait, a resize-only control and a resize plus VAE reconstruction](figures/animagine-xl-4-vae-control.png)

At 64 px, the VAE adds **0.66 RGB levels** of mean absolute change on portrait 35 and **0.71** on portrait 21 relative to the resize-only control. The resize round trip alone changes these images by **5.15** and **3.49** levels. Both controls preserve the head turn and wink. This gives the redraw a baseline for pixel changes caused by interpolation and compression. [Control measurements](../research-results/resolution64/study/animagine-xl-4-diagnostic-402101/vae-control.csv)

#### The eye mark survives the redraw

![Portrait 35 at native resolution, after resize alone and after two Animagine redraws, all displayed at 64 px](figures/animagine-xl-4-redraw-pilot.png)

The two redraws change **6.11** and **9.05** RGB levels on average relative to the resize control. The stronger edit gives the larger eye a darker upper lid. The dark mark beside the smaller eye remains. The jaw angle and three-quarter view survive at both strengths, and the small mouth is harder to resolve after the stronger redraw. The detected yaw proxy moves from 0.237 to 0.222 and 0.215. All three values remain outside the near-frontal eye gate, so the aperture numbers are descriptive for this turn. We retain the guided native model for the demo. [Pilot measurements](../research-results/resolution64/study/animagine-xl-4-diagnostic-402101/redraw-measures.csv) · [Sampler settings](../research-results/resolution64/study/animagine-xl-4-diagnostic-402101/redraw-settings.json) · [Verified pretrained weight hashes](../research-results/resolution64/study/animagine-xl-4-diagnostic-402101/snapshot-manifest.json)
