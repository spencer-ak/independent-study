# Observed marine gym results

Two passes, five unique smoke cases per model; RL did not run. Invalid actions are totals over ten executions per model.

| Model | File GB | Success, pass 1 | Success, pass 2 | Mean return | Median episode seconds | Invalid actions |
| --- | --- | --- | --- | --- | --- | --- |
| FP16 | 4.070 | 2/5 | 2/5 | 0.368 | 6.799 | 0 |
| Q4_K_M | 1.282 | 1/5 | 1/5 | 0.076 | 6.931 | 10 |

File size reduction: 68.487952%. Timings exclude model loading, include episode requests and retrieval, and reflect server prefix reuse. This small repeated-case run does not establish general accuracy or a stable speed difference.
