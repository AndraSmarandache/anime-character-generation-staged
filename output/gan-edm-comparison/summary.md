# Final GAN versus EDM at 64 × 64

EDM was closer to the held-out test distribution and repeated similar portraits less often. The final GAN had lower median eye-geometry deviation on the measurable portraits in the face audit.

## Shared test results

Each model generated 940 portraits. Both were scored against the same 940 of 964 approved test portraits, chosen with the existing test permutation (seed 4110), using the same frozen Inception pool3 features. GAN generation used the published primary seed bank. EDM used seed 41, 18 Heun steps, and no guidance. The GAN's FID and KID reproduced the published primary results to the reported precision. EDM had lower KID on each of five disjoint groups of 188 images per source.

| Measure | Final GAN | EDM |
| --- | ---: | ---: |
| FID ↓ | 67.06 | 30.02 |
| KID ↓ | 0.03468 | 0.01108 |
| Coverage ↑ | 34.36% | 77.45% |
| Precision ↑ | 54.89% | 67.66% |
| Feature-near pairs ↓ | 16.56% | 5.04% |
| dHash-near pairs ↓ | 0.588% | 0.000% |
| Exact duplicates within generated samples | 0 | 0 |

A feature-near pair falls within the first-percentile cosine distance among real test pairs. A dHash-near pair differs by at most three hash bits. The sample grid shows 24 random draws per model, selected without quality filtering.

## Face and eye audit

The frozen detector and landmark evaluator scored 160 prespecified positions per model and 160 real test portraits. Geometry deviation is the median amount outside the pose-specific bounds calibrated on validation. Lower is better for deviations. Medians use only measurable faces.

| Measure | Real test | Final GAN | EDM |
| --- | ---: | ---: | ---: |
| Strong single faces out of 160 | 160 | 158 | 160 |
| Measurable faces out of 160 | 160 | 156 | 158 |
| Median face geometry deviation ↓ | 0.00738 | 0.01984 | 0.02031 |
| Median eye geometry deviation ↓ | 0.00000 | 0.00384 | 0.00863 |
| Median eye aperture deviation ↓ | 0.00000 | 0.00006 | 0.00831 |

These are automated measurements for this specific sample. The landmark measures and the distribution metrics address different aspects of the outputs.

## Checkpoints and training exposure

The GAN used the selected contour-structure checkpoint at 28,000 updates and trained on 7,863 approved portraits. EDM used the base EMA checkpoint at 37,500 updates and trained on 13,473 portraits from an earlier screen of the native training split. The approved test portraits are contained in the original native held-out test split. Its RGB images had zero exact-pixel overlap with the original native training split. The result compares two trained checkpoints with different training data and budgets. It does not isolate the effect of the model architecture.

[Metrics](metrics.csv) · [Face metrics](face-metrics.csv) · [Protocol and checkpoint hashes](protocol.json) · [Sample grid](sample-grid.png)
