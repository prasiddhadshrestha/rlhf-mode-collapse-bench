# Stylometry Comparison: `human_public_domain` (n=10) vs. `ai_rlhf_control_v1` (n=10)

| Metric | Human Mean (+/- SD) | AI Mean (+/- SD) | Delta (AI - Human) | Cohen's d |
| :--- | ---: | ---: | ---: | ---: |
| `mean_sentence_len` | 23.260 (+/- 5.623) | 17.389 (+/- 0.600) | -5.871 | -1.468 |
| `sentence_len_std` | 12.598 (+/- 3.585) | 2.482 (+/- 0.541) | -10.117 | -3.946 |
| `cv_burstiness` | 0.547 (+/- 0.110) | 0.143 (+/- 0.032) | -0.404 | -4.999 |
| `short_sentence_ratio` | 0.096 (+/- 0.113) | 0.000 (+/- 0.000) | -0.096 | -1.210 |
| `long_sentence_ratio` | 0.354 (+/- 0.140) | 0.000 (+/- 0.000) | -0.354 | -3.570 |
| `mattr_50` | 0.774 (+/- 0.026) | 0.939 (+/- 0.016) | +0.165 | +7.554 |
| `cliche_per_1k_words` | 0.310 (+/- 0.979) | 49.239 (+/- 3.297) | +48.929 | +20.117 |
| `triad_per_1k_words` | 3.613 (+/- 2.645) | 23.879 (+/- 5.075) | +20.266 | +5.008 |
| `punct.em_dash_per_1k` | 3.491 (+/- 4.977) | 0.000 (+/- 0.000) | -3.491 | -0.992 |
| `punct.semicolon_per_1k` | 9.947 (+/- 7.922) | 1.039 (+/- 2.191) | -8.908 | -1.533 |
| `punct.question_per_1k` | 2.140 (+/- 5.128) | 0.000 (+/- 0.000) | -2.140 | -0.590 |
| `punct.comma_per_1k` | 72.596 (+/- 22.938) | 95.462 (+/- 13.965) | +22.867 | +1.204 |

*Interpretation: Negative Cohen's d on `cv_burstiness` / `sentence_len_std` indicates stylometric mode collapse toward flat sentence cadence; positive Cohen's d on `cliche_per_1k_words` / `triad_per_1k_words` indicates RLHF phrase inflation.*
