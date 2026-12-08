# From the archive to a fair split

Open the [executed notebook](../notebooks/01_eda_and_preprocessing.ipynb) alongside this guide. Start with one drawing. How many times does it appear in the archive? Does it keep its eyelid lines when we make it smaller? Could a copy end up in the training set while its twin ends up in the test set?

## Is this the right download?

A Kaggle address such as `soumikrakshit/anime-faces` is not fixed. The uploader can publish a new version, and a plain download returns the latest one. The dataset named in the brief already returns HTTP 404. A changed release would change every count and split below without a warning. The download therefore requests `datasetVersionNumber=1`. [Kaggle API](https://www.kaggle.com/docs/api)

A version number is only a request. SHA-256 checks the bytes that arrived. It reads the whole 462 MB ZIP and returns 64 hexadecimal characters. Changing a single byte gives a completely different result, so a match means the file is the one we inspected.

```text
expected = b50c3f2e1bbad0d119f8c5748a0d01138cb56152fb8997ce5c8b139129bf3c23
```

![Five inputs passed through a cryptographic hash function, with very different digests for inputs that differ by one letter](images/hash-avalanche.png)

*Compare the last three inputs. Swapping a few letters changes the whole digest. The diagram uses SHA-1, and SHA-256 behaves the same way with a longer digest.* [Avalanche effect](https://en.wikipedia.org/wiki/Avalanche_effect) · [Python `hashlib.file_digest`](https://docs.python.org/3/library/hashlib.html#hashlib.file_digest)

The check stops three problems before any analysis runs. A dropped connection can leave a truncated ZIP. Kaggle could serve different content under the same version. A wrong file could sit in `data/raw/`. A new download first goes into a temporary folder and moves into `data/raw/` only after the fingerprint matches. A partial file is never cached for the next run.

Watch: [SHA: Secure Hashing Algorithm, Computerphile](https://www.youtube.com/watch?v=DMtFhACPnTY) · [Hashing Algorithms and Security, Computerphile](https://www.youtube.com/watch?v=b4b8ktEV4Bg)

## What counts as one image?

Anime Faces v1 lists **21,551 images**. The ZIP contains **43,102 PNG entries** because `data/` and `data/data/` have the same 21,551 files byte for byte. The audit reads the outer folder, records each decoded image's mode and dimensions, and checks its pixels. Every outer file decoded as a square 64 × 64 RGB image. The archive had no class labels or annotations. [Source release](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1) · [Notebook outputs](../notebooks/01_eda_and_preprocessing.ipynb)

The notebook reads `data/X.png` and `data/data/X.png` for every name and compares them. All 21,551 pairs match, so the nested folder adds nothing. It then fingerprints every outer file and keeps the fingerprints in a set, which stores each value once. The set holds **17,029** values. The other **4,522** files repeat a file under a different number. An image stored three times adds two of those repeats.

Repeats matter for evaluation. A copy in the training set and its twin in the test set would let the model score well on a drawing it has already seen. Byte fingerprints miss two PNGs that store the same pixels with different compression. `prepare()` in [the project code](../src/face_data.py) therefore fingerprints the decoded RGB pixels. It also finds 17,029 distinct images, so no extra repeats were hiding behind different encodings.

`prepare()` performs the rest of the preparation in one pass over the 21,551 outer files:

1. Decode each PNG and record files that fail. None failed.
2. Fingerprint the decoded pixels and keep the first file for each fingerprint.
3. Store a 32 × 32 copy and a difference hash for each kept image.
4. Add the pixels to the RGB histogram, then record brightness and sharpness.
5. Group lookalike images, shuffle the groups with seed 28 and split them 80/10/10.
6. Write `train.npy`, `val.npy`, `test.npy`, `audit.csv`, `manifest.csv` and `corrupt.csv`.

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

### Why an exact fingerprint is not enough

A small colour shift or a changed mouth changes the project’s exact fingerprint because it changes the decoded RGB pixels. A lossless re-save that preserves those pixels and the image dimensions preserves this fingerprint. A difference hash keeps the rough light and dark layout of the face, so lookalikes can receive nearly the same 64 bits. Comparing raw pixels would mean checking 12,288 values per pair, and a one-pixel shift can move an edge across many positions. [Neal Krawetz, Kind of Like That](https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html) · [Perceptual hashing](https://en.wikipedia.org/wiki/Perceptual_hashing)

### Follow one face through the hash

![Two lookalike faces, 11159.png and its open-mouth version 14606.png, shown in colour, in grey, as 9 by 8 thumbnails with brightness values and as 8 by 8 grids of answers](images/dhash-worked-example.png)

*Real values from notebook 01. Read the top row from left to right, then find the red box in both answer grids.* [Notebook 01](../notebooks/01_eda_and_preprocessing.ipynb)

Take `data/11159.png`. Its top-left pixel `(153, 155, 167)` becomes `0.299 × 153 + 0.587 × 155 + 0.114 × 167 ≈ 156` in grey. A Lanczos resize then reduces the face to 9 columns and 8 rows. The size is chosen for the count: nine pixels in a row give eight neighbour pairs, and eight rows give 64 answers. A larger thumbnail would react to small edits. A smaller one would give different faces the same code. The resize method is explained [below](#how-lanczos-shrinks-a-face).

```text
        c0   c1   c2   c3   c4   c5   c6   c7   c8
row 0  200  226  213  204  180  218  207  212  159
row 1  221  205  196  203  231  209  196  203  211
row 2  229  145   92  158  246  147   96  154  240   ← 92 and 96 are the eyes
row 3  227  184   83  171  253  164  101  204  231
row 4  206  203  217  243  239  248  210  191  224
row 5  168  186  152  250  241  250  155  190  196
row 6  104  189  159  178  223  196  145  200  113
row 7  113  102   75  125  214  158   78  144   65
```

The code compares the thumbnail with a copy of itself shifted by one column. `small[:, 1:]` keeps all rows and drops the first column. `small[:, :-1]` keeps all rows and drops the last column. Both are 8 × 8, and `>` compares them position by position, so each pixel meets its left neighbour. [NumPy indexing](https://numpy.org/doc/stable/user/basics.indexing.html)

```text
row 0:         200  226  213  204  180  218  207  212  159
brighter?           yes  no   no   no   yes  no   yes  no
answers:             1    0    0    0    1    0    1    0
```

Row 0 gives `1 0 0 0 1 0 1 0`. All eight rows give the grid in the fourth panel.

### From 64 answers to one number

`np.packbits` turns each row of eight answers into one byte. The positions are worth 128, 64, 32, 16, 8, 4, 2 and 1. [NumPy `packbits`](https://numpy.org/doc/stable/reference/generated/numpy.packbits.html)

```text
row 0:   1    0    0    0    1    0    1    0
worth: 128   64   32   16    8    4    2    1
         128           +     8     +    2      = 138

all rows: [138, 51, 51, 51, 105, 171, 178, 50]
```

`int.from_bytes(..., "big")` joins the eight bytes into one integer. It works like decimal place value. In `345 = 3 × 10² + 4 × 10¹ + 5 × 10⁰`, each place is worth ten times the next because a digit has ten values. A byte has 256 values, so each place is worth 256 times the next. [Python `int.from_bytes`](https://docs.python.org/3/library/stdtypes.html#int.from_bytes)

```text
code = byte0 × 256⁷ + byte1 × 256⁶ + … + byte7 × 256⁰

138 × 256⁷ =  9,943,947,977,234,055,168
 51 × 256⁶ =     14,355,223,812,243,456
 51 × 256⁵ =         56,075,093,016,576
 51 × 256⁴ =            219,043,332,096
105 × 256³ =              1,761,607,680
171 × 256² =                 11,206,656
178 × 256¹ =                     45,568
 50 × 256⁰ =                         50
code       =  9,958,359,496,955,507,250  =  0x 8a 33 33 33 69 ab b2 32
```

In hexadecimal, each byte takes exactly two characters, so each pair is one row of the face. Since `256 = 2⁸`, the same number can be written one answer at a time. Here `k` counts answers from row 0, left, to row 7, right:

```text
code = Σ bitₖ × 2^(63 − k)      for k = 0 … 63
```

The first answer is worth `2⁶³ = 9,223,372,036,854,775,808`. The last is worth `1`.

![One 32-bit integer stored as four bytes in little-endian and big-endian order](images/endianness-32bit.png)

*Follow `0A` in both columns. Big-endian puts the most significant byte first, which is the order the hash uses. Any fixed order would work, because comparisons count differing bits wherever they sit. Python 3.11 and later use `"big"` by default.* [Endianness](https://en.wikipedia.org/wiki/Endianness) · Watch: [Endianness Explained With an Egg, Computerphile](https://www.youtube.com/watch?v=NcaiHcBvDR4)

"64-bit" describes the information, not the memory. A C or Java `int` is a fixed 4-byte box that stops at 2,147,483,647. A Python `int` grows to fit its value, so `2 ** 200` works. The code needs exactly 64 binary digits, and `(9958359496955507250).bit_length()` returns `64`. As a Python object it occupies 36 bytes, including bookkeeping. Fixed sizes matter only when the codes go into a NumPy array:

| Type | Largest value | Holds this code? |
| --- | ---: | --- |
| `int32` | 2,147,483,647 | No |
| `int64` | 9,223,372,036,854,775,807 | No: one bit stores the sign |
| `uint64` | 18,446,744,073,709,551,615 | Yes |

This code starts with a 1 bit, so it exceeds `2⁶³` and only an unsigned 64-bit integer can hold it. The project keeps the codes in a Python list and avoids the limit.

### Counting the differences

XOR (`^`) gives 1 wherever two codes disagree, and `.bit_count()` counts those positions. The result is the Hamming distance. Values near 0 indicate the same layout. Across 90,000 random pairs from this dataset, faces disagree in 26 of the 64 positions on average and in at least 15 for 99% of pairs. All portraits share a similar layout, so the average sits below the 32 of random bits. [Hamming distance](https://en.wikipedia.org/wiki/Hamming_distance) · [Python `int.bit_count`](https://docs.python.org/3/library/stdtypes.html#int.bit_count)

![A cube whose corners are the eight 3-bit binary numbers, with edges joining numbers that differ in one bit](images/hamming-cube-3bit.png)

*Walk from `000` to `111` along the edges. Each step flips one bit, so the shortest route has three steps and the Hamming distance is 3. The hash does the same with 64 bits.*

`14606.png` is the same portrait with an open mouth. Its code is `0x8a33333369aab232`, and only row 5 changes, from `ab` to `aa`. XOR leaves one bit at position 47, which is row 5, answer 7. That answer is worth `2^(63 − 47) = 2¹⁶ = 65,536`, and the two codes differ by exactly that amount.

| Image | Row 5 thumbnail | c7 → c8 | Answer |
| --- | --- | --- | --- |
| `11159.png` | `168 186 152 250 241 250 155 190 196` | 190 → 196 | 1 |
| `14606.png` | `163 190 154 243 207 240 155 199 185` | 199 → 185 | 0 |

The mouth darkens the centre of row 5 from 241 to 207. That cell stays darker than both neighbours, so its answers keep their values. The hash records the direction of each change and ignores its size. Subtracting codes does not measure similarity: flipping the first answer would change the number by `2⁶³` and still count as one bit.

### Searching 144,984,906 pairs

The 17,029 distinct images form `17,029 × 17,028 / 2 = 144,984,906` pairs, too many to compare one by one in Python. The code cuts each 64-bit code into four 16-bit bands. Three differing bits can touch at most three bands, so a pair within distance 3 shares at least one band exactly. Each band value has a bucket, and an image is compared only with earlier images in its four buckets. A limit of four bits would allow all four bands to differ, so the function refuses distances above three.

![Ten pigeons in nine boxes, so one box holds two pigeons](images/pigeonhole.jpg)

*Ten pigeons and nine boxes mean that one box holds two. The bands reverse the idea: four bands and at most three differences mean that one band has no difference.* [Pigeonhole principle](https://en.wikipedia.org/wiki/Pigeonhole_principle)

### Joining groups

`near_groups` tracks groups with a union-find structure. `parent` starts as `[0, 1, 2, …]`, so every image leads its own group. `root(i)` follows parent links until it reaches an image that points to itself. When two images match, one leader is pointed at the other and the groups merge. `parent[i] = parent[parent[i]]` shortens the links while it walks and leaves the result unchanged. [Disjoint-set data structure](https://en.wikipedia.org/wiki/Disjoint-set_data_structure) · Watch: [Union Find Introduction, WilliamFiset](https://www.youtube.com/watch?v=ibjEGG7ylHk)

The code connects images whose hashes differ in at most three positions. Groups chain. If A matches B and B matches C, all three join even when A and C differ by more than three bits. Each connected group stays in one split. Each group represents the similarity rule used here.

![The six largest similarity groups, one per row, with the number of differing hash bits under each face](images/similarity-groups.png)

*Real output from notebook 01. 431 of the 16,511 groups hold two or more images, 949 in total. Find `14606.png` in the top row. Then find the face marked 6 bits in the second row, which joined through another member of its group.* [Notebook 01](../notebooks/01_eda_and_preprocessing.ipynb)

![GroupShuffleSplit example with every group placed together within a split](images/group-shuffle-split.png)

*Read a row from left to right. Each block of samples from the same group stays on one side of that split. The notebook uses this grouping principle for one fixed train, validation and test split.* [scikit-learn gallery](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cv_indices.html)

| Split | Portraits | Groups |
| --- | ---: | ---: |
| Train | 13,647 | 13,208 |
| Validation | 1,697 | 1,651 |
| Test | 1,685 | 1,652 |

Seed `28` shuffles the sorted group identifiers. We allocate roughly 80%, 10% and 10% of the groups. The image counts vary because groups can hold several portraits. The notebook checks that every RGB fingerprint is unique in the manifest and that every group has exactly one split.

## How Lanczos shrinks a face

Shrinking 64 columns to 9 makes each new pixel stand for about 7 old ones. Lanczos computes each new pixel as a weighted average of nearby old pixels. Close pixels count most, further pixels count less, and some count negatively. The difference hash, the 32 × 32 training arrays and the 64 px check all use this resize. [Pillow filters](https://pillow.readthedocs.io/en/stable/handbook/concepts.html#filters) · [Lanczos resampling](https://en.wikipedia.org/wiki/Lanczos_resampling)

For a short animated introduction, start at the ringing chapter and follow the curve around a sharp change in brightness. The next chapter introduces the Lanczos filter. [Interpolation in 5 minutes, Graphics in 5 Minutes, at 3:33](https://www.youtube.com/watch?v=Xj129kA3Ci0&t=213s) · [Lanczos at 4:19](https://www.youtube.com/watch?v=Xj129kA3Ci0&t=259s)

### The recipe before the formula

A weighted average works like a grade averaged over course credits. A 9 in a 6-credit course and a 10 in a 2-credit course give `(6 × 9 + 2 × 10) / 8 = 9.25`, not the plain `9.5`. Lanczos treats old pixels as the grades and reads their credits, the weights, off a curve. Pillow repeats four steps for every new pixel:

1. Place the centre of the new pixel on the old grid.
2. Measure each old pixel's distance from that centre, `t`, in steps of one new pixel.
3. Read that pixel's weight off the curve at distance `t`.
4. Multiply each value by its weight, add the products and divide by the sum of the weights.

The formula in the next section only draws the curve. To follow a resize, you need its shape: 1 at the centre, 0 at the neighbouring centres, small dips below zero near `t = ±1.5`, and 0 beyond `t = ±3`.

![One face beside its 9 × 8 grey thumbnails from nearest, box and Lanczos resizing, with every value printed and the left eye outlined](images/resize-methods.png)

*Compare the outlined eye across the three thumbnails. Nearest copies one old pixel (80). Pillow's box filter averages the block, and the bright skin lifts the eye to 102. Lanczos gives 92. In row 2, column 6, nearest lands on one black hair pixel (11), while the averaging filters give 110 and 96.* [Pillow filters](https://pillow.readthedocs.io/en/stable/handbook/concepts.html#filters)

Four old pixels on one row show the steps. The two pixels at `t = ±2.5` would add only `0.024` each and are left out.

![Four old pixels with values 200, 200, 200 and 40, the Lanczos curve with each pixel's weight, and bars of value times weight that sum to 223](images/lanczos-steps.png)

*Read the figure from top to bottom. The red points sit in the dips, so pixels A and D subtract.*

| Pixel | t | Weight | Value | Value × weight |
| --- | ---: | ---: | ---: | ---: |
| A | −1.5 | −0.135 | 200 | −27.02 |
| B | −0.5 | 0.608 | 200 | 121.59 |
| C | 0.5 | 0.608 | 200 | 121.59 |
| D | 1.5 | −0.135 | 40 | −5.40 |
| **Sum** | | **0.946** | | **210.75** |

The result is `210.75 / 0.946 = 222.9 → 223`, brighter than any of the four inputs. Dividing by the weight sum keeps a flat area unchanged: four pixels of 200 give `200 × 0.946 / 0.946 = 200`.

To see where the extra brightness comes from, measure every pull from 200. A pixel pulls by `weight × (value − 200)`. A, B and C equal 200 and pull by 0. D pulls by `−0.135 × (40 − 200) = +21.6`, so the result is `200 + 21.6 / 0.946 = 222.8`. A positive weight pulls the result towards a pixel's value. A negative weight pushes it away. The dark pixel therefore pushes the skin beside it brighter, and the edge gains contrast. Pillow clips results to 0–255. The overshoot beside an edge is called ringing. [Ringing artifacts](https://en.wikipedia.org/wiki/Ringing_artifacts)

![Animation of a 3 × 3 kernel with 5 in the centre and −1 on each side sliding over a grid of numbers and writing each weighted sum into an output grid](images/convolution-animation.gif)

*Follow the first output: `5 × 7` minus the side neighbours 7, 7, 6 and 6 gives 9, although no input exceeds 7. The negative weights cause the same overshoot as 223 > 200.* Animation by Michael Plotke, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:2D_Convolution_Animation.gif)

| The animation | Lanczos in Pillow |
| --- | --- |
| Nine fixed numbers in a 3 × 3 kernel | Weights read off the curve at each pixel's distance |
| Weights already sum to 1 (5 − 4), so there is no division | Divides by the weight sum |
| Moves one input pixel at a time | Moves 7.11 old pixels at a time, so a row of 64 gives 9 |
| Works in 2D at once | Shrinks across first (64 → 9), then down (64 → 8) |

### Two sinc functions make the weight curve

```text
L(t) = sinc(t) × sinc(t / 3)    when −3 < t < 3, otherwise 0
sinc(t) = sin(π × t) / (π × t), and sinc(0) = 1
```

`sin(π × t)` is a wave that crosses zero at every whole number. The reason comes from a circle of radius 1. Walk anticlockwise from its right-hand point and measure the angle by the distance walked, in radians. The whole circle is `2π × 1 = 2π` long, so a half turn is `π`. `sin(angle)` is the walker's height above the centre line. The walker sits on that line only at the start and after each half turn: `0, π, 2π, 3π, …`

![A point moving around a circle while its height draws the sine curve, with the axis marked 0, π/2, π, 3π/2 and 2π](images/sine-curve-drawing.gif)

*Watch the dot reach `π` and `2π` on the axis. At those moments, the point on the circle sits on the centre line, so the curve touches 0.* [Sine and cosine](https://en.wikipedia.org/wiki/Sine_and_cosine) · Watch: [Introduction to radians, Khan Academy](https://www.youtube.com/watch?v=EnwWxMZVBeg) · [Unit Circle Definition of Trig Functions, Khan Academy](https://www.youtube.com/watch?v=ZffZvSH285c)

Multiplying by π makes `t` count half turns. A whole number of half turns lands on the centre line, so `sin(π × t) = 0` for every whole `t`. Halfway between, the walker reaches the top or the bottom.

| t | Angle π t | Degrees | Turns | Walker's position | sin(π t) |
| ---: | ---: | ---: | ---: | --- | ---: |
| 0 | 0 | 0° | 0 | start, on the line | 0 |
| 0.5 | π/2 | 90° | ¼ | top | 1 |
| 1 | π | 180° | ½ | far side, on the line | 0 |
| 1.5 | 3π/2 | 270° | ¾ | bottom | −1 |
| 2 | 2π | 360° | 1 | back at the start | 0 |
| 2.5 | 5π/2 | 450° | 1¼ | top again | 1 |

Without π, `sin(t)` would be zero at `t = 3.14, 6.28, …`. The π moves the zeros onto whole numbers, which are whole steps of the new pixel grid. Across the face, one step is 7.11 old pixels. In the [eye-pixel weights figure](#one-eye-pixel-two-passes), the bars change sign near `17.78 ± 7.11` and `17.78 ± 14.22`. `np.sin(np.pi)` prints `1.2e-16` because the computer stores π rounded. The mathematical value is 0.

Dividing by `π × t` shrinks the wave as `t` moves away from zero. At `t = 0`, the formula reads `0 ÷ 0`, but nearby values approach 1. At `t = 0.01`, it gives `0.9998`, so `sinc(0)` is defined as 1. [Sinc function](https://en.wikipedia.org/wiki/Sinc_function)

| t | sin(π t) | ÷ π t | sinc(t) |
| ---: | ---: | ---: | ---: |
| 0.5 | 1 | 1.571 | 0.637 |
| 1 | 0 | 3.142 | 0 |
| 1.5 | −1 | 4.712 | −0.212 |
| 2 | 0 | 6.283 | 0 |
| 2.5 | 1 | 7.854 | 0.127 |

![Graph of the normalised sinc function from −6 to 6, with a tall central peak and shrinking ripples on both sides](images/sinc-function.png)

*Follow the ripples outward. They shrink but never stop, so every pixel in the image would receive a small weight.*

Lanczos cuts the wave at `t = ±3`. It multiplies by a three-times wider sinc, which falls smoothly from 1 at the centre to 0 at the cut. Multiplying the two rows gives the weights.

| t | 0 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sinc(t) | 1 | 0.637 | 0 | −0.212 | 0 | 0.127 | 0 |
| sinc(t / 3) | 1 | 0.955 | 0.827 | 0.637 | 0.413 | 0.191 | 0 |
| **L(t)** | **1.000** | **0.608** | **0** | **−0.135** | **0** | **0.024** | **0** |

The curve is mirrored, so negative `t` gives the same values.

![The fading wave, the wider dimmer curve and their product, the Lanczos weight curve, plotted from −3.6 to 3.6](images/lanczos-curve-pieces.png)

*Find the two dips below zero near `t = ±1.5`. They give nearby pixels negative weights.*

### Stretching the curve

`t` counts distance in stretched units. The thumbnail is 9 wide and 8 tall, so the two directions shrink by different amounts:

| Direction | Old pixels | New pixels | Old pixels per new pixel |
| --- | ---: | ---: | ---: |
| Across, the width | 64 columns | 9 columns | 64 ÷ 9 = 7.11 |
| Down, the height | 64 rows | 8 rows | 64 ÷ 8 = 8 |

The nine new columns spread evenly over the 64 old ones. New column `c` is centred at `(c + 0.5) × 7.11`, so neighbouring centres sit 7.11 old pixels apart:

```text
old columns:  0        10        20        30        40        50        60    64
              |─────────|─────────|─────────|─────────|─────────|─────────|─────|
new centres:    3.56   10.67   17.78   24.89   32.00   39.11   46.22   53.33   60.44
new column:      0       1       2       3       4       5       6       7       8
```

Treat `t` as a ruler whose marks sit 7.11 old pixels apart, the gap between new centres. Divide a distance in old pixels by 7.11 to read it in `t`. For new column 2, centred at 17.78:

| Old pixel | Distance from 17.78 | t | Meaning |
| ---: | ---: | ---: | --- |
| 17 | 0.28 | 0.04 | at the centre |
| 24 | 6.72 | 0.95 | almost one new pixel away |
| 10 | 7.28 | 1.02 | just past one new pixel away |
| 31 | 13.72 | 1.93 | almost two new pixels away |
| 3 | 14.28 | 2.01 | just past two new pixels away |

Read the ruler against the curve:

- The main hump runs from `t = −1` to `t = 1`, which is old position 10.67 to 24.89. Old columns 11 to 24 carry the large weights.
- The curve is 0 at `t = ±1`, the centres of new columns 1 and 3. An old pixel at a neighbour's centre belongs to that neighbour.
- The curve stops at `t = ±3`, about 21 old pixels from the centre, so new column 2 reads old columns 0 to 38.

A ruler with marks one old pixel apart would leave the curve unstretched. For the same pixel in old row 20:

| | Stretched, as Pillow does | Unstretched |
| --- | ---: | ---: |
| Old pixels read | 39, columns 0–38 | 6, columns 15–20 |
| Largest weight | 0.141 on column 17 | 0.869 on column 17 |
| Result | 59 | 67 |

Without the stretch, column 17 alone supplies 87% of the result. The dark eye pixel at column 14, value 42, gets no weight. Each new pixel stands for about seven old columns but would read only two or three of them.

Down, the marks sit `64 / 8 = 8` old pixels apart. Pillow squeezes each of the 64 rows from 64 values to 9 first, giving an image 9 wide and 64 tall. It rounds those values to whole numbers from 0 to 255, then squeezes each of the 9 columns from 64 values to 8. [Pillow `Resample.c`](https://github.com/python-pillow/Pillow/blob/main/src/libImaging/Resample.c)

![Random samples, two shifted copies of a Lanczos kernel with a = 3 and the smooth curve formed from all samples](images/lanczos-filtering-a3.png)

*Every black sample contributes one copy of the curve, centred on itself. The red and green dashed copies show two of them. This figure enlarges a signal, while the notebook shrinks one, but each output value is again a weighted sum of samples.* [Lanczos resampling](https://en.wikipedia.org/wiki/Lanczos_resampling)

### One eye pixel, two passes

Thumbnail row 2, column 2 holds `92`, part of the left eye. Its centre across lies at `(2 + 0.5) × 7.11 = 17.78`. Pixel centres sit at `x + 0.5`. Each old pixel from column 0 to 38 receives a weight:

```text
distance = (x + 0.5) − 17.78
t        = distance / 7.11
raw      = L(t)
weight   = raw / 7.058         7.058 is the sum of all raw weights, so the weights add up to 1
```

For `x = 17`, the distance is `−0.28`, `t = −0.04`, `L = 0.997` and the weight is `0.997 / 7.058 = 0.1413`.

![Brightness of old row 20 above a bar chart of 39 Lanczos weights, with negative weights over the bright skin on both sides](images/lanczos-eye-weights.png)

*Compare the strip with the bars. The tallest bars sit over the dark eye. The red bars sit over bright skin.*

| Old columns | Part of the curve | Total weight | Mean pixel | Contribution |
| --- | --- | ---: | ---: | ---: |
| 0–3 | small bump | +0.012 | 222, skin | +2.48 |
| 4–10 | negative dip | −0.090 | 198, skin | −16.79 |
| 11–24 | main hump | +1.152 | 104, eye | +87.54 |
| 25–31 | negative dip | −0.091 | 212, skin | −18.20 |
| 32–38 | small bump | +0.017 | 216, skin | +3.95 |
| **All** | | **1.000** | | **58.98 → 59** |

The same pass runs on all 64 old rows and produces a column of in-between values. The downward pass repeats the method on that column, centred at `(2 + 0.5) × 8 = 20.0`:

| In-between rows | Part of the curve | Total weight | Contribution |
| --- | --- | ---: | ---: |
| 0–3 | small bump | +0.012 | +2.77 |
| 4–11 | negative dip | −0.091 | −17.85 |
| 12–27 | main hump | +1.152 | +118.15 |
| 28–35 | negative dip | −0.091 | −14.23 |
| 36–43 | small bump | +0.017 | +3.35 |
| **All** | | **1.000** | **92.18 → 92** |

Pillow stores each weight as a whole number scaled by `2²² = 4,194,304` and rounds after each pass. A reimplementation of these steps reproduces all 72 thumbnail values of `11159.png`.

| Method | Value | What it does |
| --- | ---: | --- |
| Nearest | 80 | Copies the single old pixel at row 20, column 17 |
| Plain average of the 7 × 8 block | ≈ 101 | Lets the lighter pixels around the eye wash it out |
| Lanczos | 92 | Averages the region and subtracts some of the bright skin beside it |

The negative dips keep a dark feature dark beside a bright one. The hash answers therefore follow eyes, hair and face outlines.

Watch: [Resizing Images, Computerphile](https://www.youtube.com/watch?v=AqscP7rc8_M) for nearest and bilinear · [Bicubic Interpolation, Computerphile](https://www.youtube.com/watch?v=poY_nGzEEWM) for a smoother weighted kernel

## Follow an eyelid across resolutions

Cutting each side from 64 to 32 leaves one quarter as many pixel samples. Fine details such as an eyelid or a strand of hair can get averaged into nearby pixels. The notebook shows matched crops and verifies that the 64 px arrays preserve the original RGB fingerprints and the split membership. [Matched notebook figures](../notebooks/01_eda_and_preprocessing.ipynb)

![One fabric texture at its original sampling rate and after keeping every second or fourth sample](images/subsampled-textures.png)

*Look at the threads in Figure 21.2. The display makes all three panels the same size, so the change comes from the number of samples each panel carries. This book example drops samples directly. The notebook uses a Lanczos resize, which filters before reducing the resolution.* [Torralba, Isola and Freeman, Downsampling and Upsampling Images](https://visionbook.mit.edu/upsamplig_downsampling_2.html)

Watch the opening of Heidelberg University's downsampling lecture and look for the order of the two operations. Its first chapter shows filtering followed by keeping a subset of the samples. [Downsampling an Image, Fred Hamprecht, at 0:00](https://www.youtube.com/watch?v=mDDp6qoG7dA&t=0s)

## Watch next

| Topic | Video |
| --- | --- |
| How a hash fingerprints a file | [SHA: Secure Hashing Algorithm, Computerphile](https://www.youtube.com/watch?v=DMtFhACPnTY) |
| What hashes are used for | [Hashing Algorithms and Security, Computerphile](https://www.youtube.com/watch?v=b4b8ktEV4Bg) |
| Byte order and `"big"` | [Endianness Explained With an Egg, Computerphile](https://www.youtube.com/watch?v=NcaiHcBvDR4) |
| Grouping with union-find | [Union Find Introduction, WilliamFiset](https://www.youtube.com/watch?v=ibjEGG7ylHk) |
| Angles, radians and the sine wave | [Introduction to radians, Khan Academy](https://www.youtube.com/watch?v=EnwWxMZVBeg) |
| Shrinking and enlarging images | [Resizing Images, Computerphile](https://www.youtube.com/watch?v=AqscP7rc8_M) |
| Weighted resampling kernels | [Bicubic Interpolation, Computerphile](https://www.youtube.com/watch?v=poY_nGzEEWM) |

Figure credits and reuse terms are recorded in [the image credits](images/credits.md).
