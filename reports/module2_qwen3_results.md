# Module 2 Empirical Report: `Qwen3-4B-Base` vs. `Qwen3-4B` & Decoding Physics

## 1. Probability & Entropy Autopsy on Public-Domain Human Prose

| Model | Mean Cross-Entropy | Mean Perplexity | Next-Token Entropy (nats) | Mean Top-1 Prob |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3-4B-Base` | 3.0702 | 23.12 | 2.9646 | 0.4104 |
| `Qwen/Qwen3-4B` | 3.6693 | 40.76 | 1.9790 | 0.5570 |

## 2. Zero-Training Decoding Physics Shootout (Module 1 Stylometry Ruler)

| Group / Preset | `cv_burstiness` | `cliche / 1k` | `triad / 1k` | `mattr_50` | `tok/s` | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `human_public_domain` (ref) | 0.547 | 0.31 | 3.61 | 0.774 | n/a | n/a |
| `base_raw` | 0.541 | 0.00 | 2.35 | 0.785 | 12.0 | 2615 |
| `instruct_default` | 0.284 | 3.03 | 4.71 | 0.794 | 11.9 | 4434 |
| `instruct_min_p` | 0.279 | 2.58 | 7.80 | 0.812 | 11.8 | 4429 |
| `instruct_logit_clamp` | 0.281 | 2.67 | 4.65 | 0.823 | 11.8 | 4428 |
