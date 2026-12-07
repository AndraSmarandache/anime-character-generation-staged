# From the archive to a fair split

Open the [executed notebook](../notebooks/01_eda_and_preprocessing.ipynb) alongside this guide. Start with one drawing. How many times does it appear in the archive? Does it keep its eyelid lines when we make it smaller? Could a copy end up in the training set while its twin ends up in the test set?

## What counts as one image?

Anime Faces v1 lists **21,551 images**. The ZIP contains **43,102 PNG entries** because `data/` and `data/data/` have the same 21,551 files byte for byte. The audit reads the outer folder, records each decoded image's mode and dimensions, and checks its pixels. Every outer file decoded as a square 64 × 64 RGB image. The archive had no class labels or annotations. [Source release](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1) · [Notebook outputs](../notebooks/01_eda_and_preprocessing.ipynb)

## One pixel has three numbers

Pick a coordinate in a 64 × 64 RGB image. Three values between 0 and 255 sit there, one per channel. The entire image needs `64 × 64 × 3 = 12,288` channel values. A histogram counts how often a value appears in each channel. Two images can share the same counts with their pixels arranged entirely differently.

![Four Webb exposures of the same view at different wavelengths, shown with their assigned colours](images/webb-filter-exposures.jpg)

*At 3:34 in the full video, Alyssa Pagan shows four filtered views with colours assigned. Pick a detail, such as a bright star, and look for it in each view.* [NASA source and full credits](https://science.nasa.gov/asset/webb/composing-webb-telescope-images/) · [YouTube at 3:34](https://www.youtube.com/watch?v=BA9u4Cze7MA&t=214s)

![The combined Webb image of the Cosmic Cliffs, with orange dust and a blue star field](images/webb-color-composite.jpg)

*At 4:12, the coloured layers appear as one image. Webb maps instrument exposures into display colours. An anime PNG already stores three channel values per pixel.* [YouTube at 4:12](https://www.youtube.com/watch?v=BA9u4Cze7MA&t=252s)

## Brightness and sharpness answer different questions

For inspection, Pillow converts a pixel `(R, G, B)` to one luma value. A pixel with `(200, 100, 50)` gives about `124` after rounding. The notebook averages those values for its brightness score. The arrays kept for training still store all three RGB channels. [Pillow conversion rule](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.convert)

```text
L ≈ 0.299 × R + 0.587 × G + 0.114 × B
brightness = mean(L over the image)
```

![The same astronaut photograph in colour and grayscale from the scikit-image gallery](images/rgb-to-grayscale.png)

*The grayscale panel keeps the suit's outlines and folds. The colours of the mission patch collapse into shades of grey. The gallery uses its own RGB weights, while the formula above follows Pillow.* [scikit-image example](https://scikit-image.org/docs/stable/auto_examples/color_exposure/plot_rgb_to_gray.html)

Sharpness asks how fast brightness changes over short distances. Imagine a bright pixel with value `200` and four neighbours of value `40`. The discrete Laplacian there is `4 × 40 − 4 × 200 = −640`. In a flat area where all five values equal `40`, the response is zero. The variance of the responses gives the notebook's sharpness score. A busy fringe can score higher than a smooth face because it has more edges, so use the score to find examples worth inspecting. [SciPy Laplace filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.laplace.html) · [Szeliski, Image Processing](https://szeliski.org/Book/)

```text
Laplacian at a pixel = up + down + left + right − 4 × centre
sharpness = variance(Laplacian over the image)
```

![Three blur-response curves for increasing blur, from the scikit-image gallery](images/blur-scaling.png)

*The gallery applies controlled blur and shows how its responses depend on filter size. The notebook uses the Laplacian variance defined above.* [scikit-image blur demonstration](https://scikit-image.org/docs/stable/auto_examples/filters/plot_blur_effect.html)

![Measured RGB intensity and sharpness histograms for all 21,551 outer PNGs](images/anime-pixels-and-sharpness.png)

*Real audit output from notebook 01. The left panel counts pixels in each RGB channel. The right panel counts images by Laplacian variance. Read the tails alongside the illustrated samples in the notebook.* [Notebook 01](../notebooks/01_eda_and_preprocessing.ipynb)

## Keep similar drawings together

SHA-256 of the dimensions and decoded RGB bytes groups exact copies. This leaves **17,029 distinct pixel arrays**. For near copies, a horizontal difference hash shrinks luminance to a 9 × 8 thumbnail and compares each pixel to the one on its right. A row like `10, 12, 12, 5` becomes `100`. Eight rows of eight comparisons give 64 bits. Hamming distance counts the positions where two hashes disagree. [ImageHash reference implementation](https://github.com/JohannesBuchner/imagehash) · [Project code](../src/face_data.py)

The code connects images whose hashes differ in at most three positions. Four bands of 16 bits make the search practical. With at most three differing bits, at least one band must match exactly. Each connected group stays in one split. A chain can connect endpoints that differ by more than three bits. Each group represents the similarity rule used here.

![GroupShuffleSplit example with every group placed together within a split](images/group-shuffle-split.png)

*Read a row from left to right. Each block of samples from the same group stays on one side of that split. The notebook uses this grouping principle for one fixed train, validation and test split.* [scikit-learn gallery](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cv_indices.html)

| Split | Portraits | Groups |
| --- | ---: | ---: |
| Train | 13,647 | 13,208 |
| Validation | 1,697 | 1,651 |
| Test | 1,685 | 1,652 |

Seed `28` shuffles the sorted group identifiers. We allocate roughly 80%, 10% and 10% of the groups. The image counts vary because groups can hold several portraits. The notebook checks that every RGB fingerprint is unique in the manifest and that every group has exactly one split.

## Follow an eyelid across resolutions

Cutting each side from 64 to 32 leaves one quarter as many pixel samples. Fine details such as an eyelid or a strand of hair can get averaged into nearby pixels. The notebook shows matched crops and verifies that the 64 px arrays preserve the original RGB fingerprints and the split membership. [Matched notebook figures](../notebooks/01_eda_and_preprocessing.ipynb)

![One fabric texture at its original sampling rate and after keeping every second or fourth sample](images/subsampled-textures.png)

*Look at the threads in Figure 21.2. The display makes all three panels the same size, so the change comes from the number of samples each panel carries. This book example drops samples directly. The notebook uses a Lanczos resize, which filters before reducing the resolution.* [Torralba, Isola and Freeman, Downsampling and Upsampling Images](https://visionbook.mit.edu/upsamplig_downsampling_2.html)

Figure credits and reuse terms are recorded in [the image credits](images/credits.md).
