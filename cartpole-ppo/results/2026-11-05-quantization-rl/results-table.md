| Precision | Packed actor bytes | Original successes | Fresh successes | Fresh mean return |
| --- | ---: | ---: | ---: | ---: |
| 32-bit | 19,069 | 50/50 | 199/200 | 499.75 |
| 8-bit | 6,248 | 50/50 | 199/200 | 499.75 |
| 4-bit | 4,007 | 50/50 | 199/200 | 499.62 |

Each PPO continuation below used 25,000 additional steps, a fresh optimizer and the same learning rate. Cells are mean return on the 200 fresh starts.

| Precision during continuation | Seed 101 | Seed 202 | Seed 303 | Mean across seeds |
| --- | ---: | ---: | ---: | ---: |
| 32-bit | 334.370 | 199.370 | 491.265 | 341.67 |
| 8-bit | 449.565 | 500.000 | 500.000 | 483.19 |
| 4-bit | 396.735 | 500.000 | 281.265 | 392.67 |
