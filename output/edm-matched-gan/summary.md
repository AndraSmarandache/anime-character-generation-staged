# GAN versus EDM with matched training exposure

EDM achieved the lower FID on the shared held-out test reference.

Both checkpoints used 13,473 native 64 × 64 training portraits, batch size 64, and 37,500 updates with replacement (2.4 million real image draws). The GAN retained its adversarial loss, ADA, R1, and float32 training recipe. The last 4,000 steps used the original contour loss, weight 1.9. EDM retained its denoising objective and BF16 training. This matches training examples and update budgets. Per-update compute and training recipes differ.

All rows were evaluated on the same 940 held-out portraits, with 940 draws per model and the same frozen Inception pool3 features. The EDM bank is identical to the one used in the original comparison.

| Metric | Original GAN | Matched GAN | EDM |
| --- | ---: | ---: | ---: |
| FID ↓ | 67.06 | 63.76 | 30.02 |
| KID ↓ | 0.03468 | 0.03201 | 0.01108 |
| Coverage ↑ | 34.36% | 40.11% | 77.45% |
| Feature-near pairs ↓ | 16.56% | 11.51% | 5.04% |
| dHash-near pairs ↓ | 0.588% | 0.428% | 0.000% |

## Automated face audit

| Model | Strong single face | Measurable faces | Median eye deviation ↓ |
| --- | ---: | ---: | ---: |
| Test | 160/160 | 160/160 | 0.00000 |
| GAN | 160/160 | 160/160 | 0.00577 |
| EDM | 160/160 | 158/160 | 0.00863 |

[Metrics](metrics.csv) · [Face metrics](face-metrics.csv) · [Protocol](protocol.json) · [Sample grid](sample-grid.png)
