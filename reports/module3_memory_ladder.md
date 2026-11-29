# Module 3 Memory Ladder Shootout: `Qwen/Qwen3-4B`

| Tier | `cv_burstiness` | `cliche/1k` | `mattr_50` | Held-Out PPL | Entropy | IQ (/10) | Adapt (s) | `tok/s` | VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `human_public_domain` (ref) | 0.547 | 0.31 | 0.774 | n/a | n/a | n/a | n/a | n/a | n/a |
| `instruct_baseline` | 0.273 | 3.84 | 0.797 | 36.94 | 1.9714 | 8/10 | 0.0 | 14.2 | 9693 |
| `context_prompting_kv` | 0.362 | 0.78 | 0.691 | 36.94 | 1.9714 | 8/10 | 0.0 | 12.9 | 9693 |
| `in_place_ttt_fast_weights` | 0.255 | 2.00 | 0.809 | 63.36 | 1.6016 | 6/10 | 48.3 | 14.0 | 10034 |
| `qlora_dpo_slow_weights` | 0.292 | 3.95 | 0.796 | 38.31 | 2.0961 | 6/10 | 396.5 | 6.9 | 5393 |
