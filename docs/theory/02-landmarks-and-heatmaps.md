# 2. Landmarks and heatmaps

[← U-Net](01-unet.md) · [Contents](README.md) · [Next: reconstruction losses →](03-reconstruction-losses.md)

## The 28 points of an anime face

The project's annotations come from hysts' anime face detector, an HRNetV2 that predicts 28 points on near-frontal faces.

![The 28 numbered anime landmarks](figures/hysts-landmarks.jpg)

*Landmark layout from [hysts/anime-face-detector](https://github.com/hysts/anime-face-detector#anime-face-detector), MIT licence. The mean face in the background was generated with the TADNE model and is not a real drawing.*

| Indices | What they mark | How we use them |
| --- | --- | --- |
| 0–4 | face contour (cheeks, chin) | cheek width for the pose estimate |
| 5–10 | eyebrows | mirrored pairs in the pose-balance pilot |
| 11–16 | the eye on the image's left: 11 and 13 are the corners, 12 the upper lid, 14–16 the lower lid | the left-eye mask, the wink test and the layout swap |
| 17–22 | the other eye, in the same order | the right-eye mask |
| 23 | nose | head-turn estimate |
| 24–27 | mouth | the mouth mask |

The same repository shows that poses in real images form distinct clusters.

![k-means clusters of landmarks detected in real images](figures/hysts-cluster_pts.png)

*k-means clustering of landmarks detected in real images, from the [detector's README](https://github.com/hysts/anime-face-detector#anime-face-detector).*

![The mean image of each cluster](figures/hysts-cluster_mean.jpg)

*The mean image of each cluster, from the same source. Pose variation is real. A turned face can have eyes of different sizes without being wrong. This is why the earlier pilot compared geometry only against real drawings at a similar pose.*

## Two ways to predict points

**Direct coordinate regression.** The network outputs 56 numbers, an (x, y) pair for each point. `LandmarkProbe` in [src/landmarks.py](../../src/landmarks.py) works this way. It is small and fast, but it has to turn a spatial map into a vector, and that loses some precision.

**Heatmap regression.** For each point the network draws an image whose value is high where it believes the point is. The training target is a 2D Gaussian centred on the true point. The position is read off at the map's maximum.

![The output of a Hourglass network and heatmaps for several joints](figures/newell-heatmaps-fig2.png)

*Figure 2 from Alejandro Newell, Kaiyu Yang and Jia Deng, "Stacked Hourglass Networks for Human Pose Estimation", ECCV 2016. Left: the final pose, read from the maximum of each heatmap. Right: heatmaps for the neck, left elbow, left wrist, right knee and right ankle. Their target was a Gaussian with a standard deviation of 1 px.* [Paper, page 3](https://arxiv.org/pdf/1603.06937#page=3)

The advantage is that a heatmap stays a spatial map. A convolutional network can produce and consume it naturally, without translating between "image" and "list of numbers".

## Hourglass: a repeated U-Net for keypoints

![A stacked hourglass network, Figure 1](figures/newell-hourglass-fig1.png)

*Figure 1 from Newell and colleagues: several hourglass modules in sequence, each with its own intermediate heatmap prediction.* [Paper, page 1](https://arxiv.org/pdf/1603.06937#page=1)

![A single hourglass module, Figure 3](figures/newell-hourglass-module-fig3.png)

*Figure 3 from the same paper: a single module. It goes down to low resolution and back up, adding (⊕) the side branches. This is the U-Net idea with addition in place of concatenation.* [Paper, page 4](https://arxiv.org/pdf/1603.06937#page=4)

![The HRNet architecture, Figure 1](figures/sun-hrnet-fig1.png)

*Figure 1 from Ke Sun, Bin Xiao, Dong Liu and Jingdong Wang, "Deep High-Resolution Representation Learning for Human Pose Estimation", CVPR 2019. Instead of going down and back up, HRNet keeps a high-resolution branch (1×) throughout. It adds parallel branches at 2× and 4× and exchanges information between them repeatedly.* [Paper, page 1](https://arxiv.org/pdf/1902.09212#page=1)

The anime detector uses HRNetV2 with 28 outputs. We run it separately from `outputs/resolution64/study/landmark-detector-external/` as an **external judge**. It plays no part in training the U-Net, so the U-Net's gradient cannot game it. The pose-balance pilot had exactly this problem: the same network supplied both the training signal and the geometry reading.

On real validation portraits at 64 px, HRNet lands about 1 px from the annotations on average for the left-eye points. That is the reference precision against which any reconstruction is compared.

## Heatmaps as an *input*

In our pilot the heatmaps are not the output but the input: they tell the U-Net where each point should be. `landmark_heatmaps` in [src/stylegan.py](../../src/stylegan.py) draws one channel per point:

```text
H_k(u, v) = exp( −((u − x_k)² + (v − y_k)²) / (2σ²) ),   σ = 0.0625 in [−1, 1] coordinates  =  2 px at 64 px
```

Feeding a network spatial maps rather than vectors has a clear precedent in SPADE, covered in [chapter 4](04-landmark-guided-inpainting.md).

## Key points

- A heatmap turns "point k is at (x, y)" into an image that a convolution can read directly.
- Hourglass and HRNet are two answers to the same problem of context plus precision: down-and-up with skips, or a permanent high-resolution branch.

**Check yourself:** why a Gaussian with σ = 2 px rather than a single lit pixel? Think about the gradient the network receives when its prediction is 3 px off.
