# Observed Pendulum RL results

All main runs trained from the same master initialization within seed for exactly 20,000 SAC steps.

| Condition | Before mean | After mean ± SD across 3 training seeds | Seed 42 | Seed 101 | Seed 202 | Packed actor bytes |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | -1303.74 | -138.37 ± 3.43 | -135.92 | -136.90 | -142.29 | 271,728 |
| 8-bit QAT | -1300.98 | -137.46 ± 0.42 | -136.98 | -137.76 | -137.64 | 74,336 |
| 4-bit QAT | -1302.64 | -136.49 ± 0.72 | -136.07 | -137.32 | -136.09 | 40,928 |

Each model was evaluated on the same 50 starts before and after training. Return is summed over 200 steps; less negative is better. The SD describes three training-seed means, not episode spread or a confidence interval.

| Separate fine-tuning pilot | Before | After | Trainable actor parameters | Packed actor bytes |
|---|---:|---:|---:|---:|
| pilot_fp32 | -145.82 | -135.61 | 67,330 | 271,728 |
| pilot_nf4_lora | -145.88 | -134.50 | 10,280 | 86,120 |

Pilot arms inherit seed 42's 5,000-step FP32 checkpoint and replay, then perform 15,000 more SAC steps with fresh optimizers and continuation seed 404. NF4 + LoRA uses frozen 4-bit blocks and rank-8 adapters. This CPU reference omits double quantization and paged optimizers; it is not a full LLM QLoRA implementation.

Packed files include actor matrices, scales, biases, metadata, and adapters when present. They exclude critics, optimizers and replay. All inference and training matrix multiplication uses FP32; no speed or runtime memory savings were measured.
