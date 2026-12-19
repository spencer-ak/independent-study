# Can a 4-bit controller learn to balance a pendulum?

My practical task was to train a small neural controller to swing a pendulum upright and keep it balanced. Gymnasium's [Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/) provides three numerical observations and accepts one continuous torque command between −2 and +2. Every episode lasts 200 steps. This is a compact feedback-control experiment relevant to studying local controllers, although it does not simulate a boat or establish maritime performance.

The reward is checkable because the simulator calculates it directly: r = −(θ² + 0.1ω² + 0.001u²), where θ is angle from upright, ω is angular velocity, and u is torque. Higher, less negative returns are better. For one observed 4-bit output at step 150 of evaluation start 43000, θ was approximately 0.057442 radians, ω was 0.000000 rad/s, and u was -0.287054. The recorded reward was -0.00338202. These quantities allow an independent numerical check, without a language-model judge. Verification also recomputed rewards from full-precision simulator states.

I compared FP32 training with 8-bit and 4-bit quantization-aware training using SAC, or Soft Actor-Critic. Within each of three training seeds, all conditions shared exactly the same initial master weights and received 20,000 environment steps. The actor had two 256-unit hidden layers and 67,330 trainable parameters. Quantization affected actor matrix weights; critics, biases, activations and optimizer states remained FP32. Quantized forward passes used rounded weights with gradients flowing to FP32 master weights.

**RL actually ran.** Each main model was evaluated before and after training on the same 50 fixed starts. The following observed results average the three independently trained seed means; ± is their sample standard deviation after training, not a confidence interval or spread across independent episodes.

| Policy | Before RL | After 20,000 steps |
|---|---:|---:|
| FP32 | -1303.74 | -138.37 ± 3.43 |
| 8-bit QAT | -1300.98 | -137.46 ± 0.42 |
| 4-bit QAT | -1302.64 | -136.49 ± 0.72 |

All three precisions started poorly and learned strong control. Recorded learning curves show most progress early, while one 8-bit seed learned more slowly before catching up. The small final differences do not establish statistical equivalence or a precision winner. This comparison measures learning from initially poor policies.

The first three evaluation starts were reserved as annotated examples before training. These are individual outputs, not success-rate estimates:

- **Output 1, start 43000:** initial FP32 reward -1443.94; trained FP32 -122.94; trained 4-bit -122.12. At step 150, the 4-bit pendulum was 3.29 degrees from upright with angular velocity 0.000 rad/s. This records balance quality within one episode.
- **Output 2, start 43001:** initial FP32 reward -1438.65; trained FP32 -116.52; trained 4-bit -116.74. At step 150, the 4-bit pendulum was 3.29 degrees from upright with angular velocity 0.000 rad/s. This records balance quality within one episode.
- **Output 3, start 43002:** initial FP32 reward -1301.05; trained FP32 -125.76; trained 4-bit -123.70. At step 150, the 4-bit pendulum was 3.29 degrees from upright with angular velocity -0.000 rad/s. This records balance quality within one episode.

I also ran a separate **[QLoRA-style](https://arxiv.org/abs/2305.14314) fine-tuning pilot**. Both arms inherited the FP32 seed-42 model and replay buffer after 5,000 training steps, then received 15,000 additional steps with fresh optimizers. Full FP32 continuation went from -145.82 to -135.61. A frozen 4-bit NF4 actor with rank-8 adapters went from -145.88 to -134.50. The adapter arm trained 10,280 actor parameters, 84.7% fewer than full actor updates. Its critics still trained in FP32. This single-parent pilot tests the core frozen-quantized-base-plus-adapters idea; it is not a from-scratch comparison or a full LLM QLoRA replication. It also changes both quantization and the allowed updates, so their separate effects are unresolved.

The exported 4-bit actor occupied 40,928 bytes versus 271,728 bytes for FP32, an 84.9% storage reduction including metadata, scales and biases. This CPU implementation unpacks weights for FP32 computation. It does not demonstrate faster inference, lower training memory, native integer kernels, double quantization or paged optimizers.

Across the main comparison and matched pilot, 210,000 new training steps ran. The audit checked optimizer updates, shared initializations, frozen adapter bases and 66 replayed example trajectories. The next experiment I would test is whether these learning and storage results persist across more seeds and under a predeclared change in physical dynamics or observation noise. Any expected robustness improvement remains a hypothesis; the results above are the measurements actually observed.
