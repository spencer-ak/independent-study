# Three annotated controller outputs

These are selected illustrative episode outputs; all 3,000 evaluated episodes are retained. The selection rule is recorded with each example.

## Example 1

First prespecified original example seed

```json
{
  "seed": 10000,
  "observations": [
    0.0016690401826053858,
    -0.00763008464127779,
    0.00742756761610508,
    -0.028407864272594452
  ],
  "fp32_return": 500.0,
  "four_bit_return": 500.0
}
```

Both policies balance for the full 500-step test, even though their weight precision differs.

[Source 1](post-training-32bit/examples/original-50-seed-10000.json)

[Source 2](post-training-4bit/examples/original-50-seed-10000.json)

## Example 2

First failing 4-bit fresh seed in ascending seed order

```json
{
  "seed": 30062,
  "fp32_return": 450.0,
  "four_bit_return": 424.0,
  "fp32_final_state": [
    2.4008772373199463,
    0.3196174204349518,
    0.004537142813205719,
    -0.08696560561656952
  ],
  "four_bit_final_state": [
    2.4003775119781494,
    0.3167969584465027,
    0.0049227094277739525,
    -0.02474525198340416
  ]
}
```

Both versions fail at this start; FP32 also drifts beyond the permitted cart position. Four-bit quantization makes this particular failure occur earlier.

[Source 1](post-training-32bit/evaluation/fresh-200.json)

[Source 2](post-training-4bit/evaluation/fresh-200.json)

## Example 3

First adaptation seed and first prespecified example start

```json
{
  "adaptation_seed": 101,
  "seed": 10000,
  "four_bit_before_extra_rl": 500.0,
  "four_bit_after_extra_rl": 500.0,
  "fresh_mean_before_extra_rl": 499.62,
  "fresh_mean_after_extra_rl": 396.735
}
```

This particular start still succeeds after extra PPO, but the run's fresh-start mean falls. A successful example alone would hide the average regression. All adaptation seeds are reported in the aggregate table.

[Source 1](post-training-4bit/examples/original-50-seed-10000.json)

[Source 2](continue-4bit-seed-101/examples/original-50-seed-10000.json)

[Source 3](continue-4bit-seed-101/evaluation/fresh-200.json)
