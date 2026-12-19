# How few bits does a CartPole controller need?

I tested whether a trained neural controller can use fewer bits per weight while preserving its behavior, then continued reinforcement learning with quantization included in its forward passes. The practical motivation is compact controllers for edge devices. CartPole provides a small, checkable experiment before applying the approach to more complicated maritime tasks.

The controller sees cart position, cart velocity, pole angle and angular velocity, then chooses a left or right push. The simulator supplies +1 reward per step. An episode ends when the pole tips too far, the cart leaves its permitted range, or 500 steps elapse. Therefore an observed 424-step episode earns exactly 424 reward. This reward needs no language-model judge or subjective answer grading.

I started from our saved PPO model, previously trained for 25,000 steps. I exported its actor in FP32, 8-bit and 4-bit formats, rounding weights separately for each output neuron. Biases and quantization scales remain FP32. Files include the same actor layers and metadata, excluding the critic and optimizer in every case. Evaluation loaded these actual packed files.

Each version faced the original 50 evaluation starts plus 200 additional starts. The observed results without further training were:

| Precision | Actor file bytes | Original successes | New successes | New mean return |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 19,069 | 50/50 | 199/200 | 499.75 |
| 8-bit | 6,248 | 50/50 | 199/200 | 499.75 |
| 4-bit | 4,007 | 50/50 | 199/200 | 499.62 |

Four-bit storage is **79.0% smaller**, including scales, biases and metadata. This is measured file compression. The reference evaluator unpacks weights into FP32 before computation; this experiment does not establish faster inference or lower runtime RAM use.

For a numerical example, the first actor layer's weight at row zero, column zero changes from −0.0545266 to −0.0576675. Its row scale is 0.0576675, so rounding weight/scale gives integer −1; multiplying by the scale reconstructs the rounded value. Four-bit weights changed 83 of 1,500 actions on a fixed set of parent-policy observations, despite nearly unchanged episode success.

**RL also ran.** For each precision, I performed three additional PPO runs using adaptation seeds 101, 202 and 303. Every run copied the same parent weights, started a fresh optimizer, and received exactly 25,000 additional steps at learning rate 0.0001. The FP32 branch controls for simply training longer. Nine runs consumed 225,000 additional training steps in total.

The low-bit branches used quantization-aware training: [PyTorch fake quantization](https://docs.pytorch.org/docs/2.14/generated/torch.fake_quantize_per_channel_affine.html) rounded actor and critic weights during forward passes, while PPO updated FP32 master weights through straight-through gradients. Saved models were reloaded before exporting their final packed actors. Mean returns on the 200 new starts were:

| Precision during extra PPO | Seed 101 | Seed 202 | Seed 303 | Across-seed mean |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 334.370 | 199.370 | 491.265 | 341.67 |
| 8-bit | 449.565 | 500.000 | 500.000 | 483.19 |
| 4-bit | 396.735 | 500.000 | 281.265 | 392.67 |

Three annotated episode outputs illustrate the findings:

1. **Starting seed 10000:** FP32 and four-bit versions both earned **500** without extra RL. Compression preserved the full tested balancing duration at this start.
2. **Starting seed 30062:** FP32 earned **450**, while four-bit earned **424**. Both eventually moved beyond the cart-position boundary. Quantization shortened this episode, but the failure also existed in FP32.
3. **Four-bit adaptation seed 101, starting seed 10000:** reward remained **500** after extra PPO. However, that run's mean across new starts fell from **499.62 to 396.735**. A successful individual example would have hidden the broader regression.

Observed compression worked well; additional RL did not reliably improve this already strong policy. Several continuation runs regressed, including FP32 controls. This does not show that RL recovery is generally ineffective: these three adaptation seeds share one parent model, use fixed physics and narrow starting conditions, and have little performance headroom.

The next experiment should repeat the comparison from independently trained parent models and use a prespecified development-set stopping rule. For this completed test, post-training four-bit quantization offers the clearest size benefit while retaining the observed success rate.
