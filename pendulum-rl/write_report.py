"""Write a short study report from the audited measurements."""
import json
import re

import numpy as np

from run_experiment import RESULTS


def read(path):
    return json.loads(path.read_text())


def main():
    summary = read(RESULTS / "summary.json")
    verification = read(RESULTS / "verification.json")
    assert verification["status"] == "passed"
    labels = {"fp32":"FP32", "qat8":"8-bit QAT", "qat4":"4-bit QAT"}
    groups = summary["groups"]
    table = ["| Policy | Before RL | After 20,000 steps |", "|---|---:|---:|"]
    for mode, label in labels.items():
        group = groups[mode]
        table.append(f"| {label} | {group['before_mean']:.2f} | {group['after_mean']:.2f} ± {group['after_between_seed_sd']:.2f} |")
    examples = []
    float_before = read(RESULTS / "fp32-seed42" / "before.json")
    float_after = read(RESULTS / "fp32-seed42" / "after.json")
    low_after = read(RESULTS / "qat4-seed42" / "after.json")
    for index, seed in enumerate(range(43000,43003)):
        initial = float_before["examples"][index]
        trained = float_after["examples"][index]
        low = low_after["examples"][index]
        late = low["trace"][150]
        angle = np.degrees(np.arctan2(late["observation"][1],late["observation"][0]))
        examples.append(f"- **Output {index+1}, start {seed}:** initial FP32 reward {initial['episode_return']:.2f}; trained FP32 {trained['episode_return']:.2f}; trained 4-bit {low['episode_return']:.2f}. At step 150, the 4-bit pendulum was {angle:.2f} degrees from upright with angular velocity {late['observation'][2]:.3f} rad/s. This records balance quality within one episode.")
    row = low_after["examples"][0]["trace"][150]
    angle = float(np.arctan2(row["observation"][1],row["observation"][0]))
    velocity, torque = row["observation"][2], row["action"][0]
    pilot_fp = summary["pilot"]["pilot_fp32"]
    pilot_lora = summary["pilot"]["pilot_nf4_lora"]
    before_bytes, after_bytes = groups["fp32"]["packed_actor_bytes"], groups["qat4"]["packed_actor_bytes"]
    saved = 100 * (1-after_bytes/before_bytes)
    actor_reduction = 100 * (1-pilot_lora["trainable_actor_parameters"]/pilot_fp["trainable_actor_parameters"])
    report = f"""# Can a 4-bit controller learn to balance a pendulum?

My practical task was to train a small neural controller to swing a pendulum upright and keep it balanced. Gymnasium's [Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/) provides three numerical observations and accepts one continuous torque command between −2 and +2. Every episode lasts 200 steps. This is a compact feedback-control experiment relevant to studying local controllers, although it does not simulate a boat or establish maritime performance.

The reward is checkable because the simulator calculates it directly: r = −(θ² + 0.1ω² + 0.001u²), where θ is angle from upright, ω is angular velocity, and u is torque. Higher, less negative returns are better. For one observed 4-bit output at step 150 of evaluation start 43000, θ was approximately {angle:.6f} radians, ω was {velocity:.6f} rad/s, and u was {torque:.6f}. The recorded reward was {row['reward']:.8f}. These quantities allow an independent numerical check, without a language-model judge. Verification also recomputed rewards from full-precision simulator states.

I compared FP32 training with 8-bit and 4-bit quantization-aware training using SAC, or Soft Actor-Critic. Within each of three training seeds, all conditions shared exactly the same initial master weights and received 20,000 environment steps. The actor had two 256-unit hidden layers and 67,330 trainable parameters. Quantization affected actor matrix weights; critics, biases, activations and optimizer states remained FP32. Quantized forward passes used rounded weights with gradients flowing to FP32 master weights.

**RL actually ran.** Each main model was evaluated before and after training on the same 50 fixed starts. The following observed results average the three independently trained seed means; ± is their sample standard deviation after training, not a confidence interval or spread across independent episodes.

{chr(10).join(table)}

All three precisions started poorly and learned strong control. Recorded learning curves show most progress early, while one 8-bit seed learned more slowly before catching up. The small final differences do not establish statistical equivalence or a precision winner. This comparison measures learning from initially poor policies.

The first three evaluation starts were reserved as annotated examples before training. These are individual outputs, not success-rate estimates:

{chr(10).join(examples)}

I also ran a separate **[QLoRA-style](https://arxiv.org/abs/2305.14314) fine-tuning pilot**. Both arms inherited the FP32 seed-42 model and replay buffer after 5,000 training steps, then received 15,000 additional steps with fresh optimizers. Full FP32 continuation went from {pilot_fp['before_mean_return']:.2f} to {pilot_fp['after_mean_return']:.2f}. A frozen 4-bit NF4 actor with rank-8 adapters went from {pilot_lora['before_mean_return']:.2f} to {pilot_lora['after_mean_return']:.2f}. The adapter arm trained 10,280 actor parameters, {actor_reduction:.1f}% fewer than full actor updates. Its critics still trained in FP32. This single-parent pilot tests the core frozen-quantized-base-plus-adapters idea; it is not a from-scratch comparison or a full LLM QLoRA replication. It also changes both quantization and the allowed updates, so their separate effects are unresolved.

The exported 4-bit actor occupied {after_bytes:,} bytes versus {before_bytes:,} bytes for FP32, an {saved:.1f}% storage reduction including metadata, scales and biases. This CPU implementation unpacks weights for FP32 computation. It does not demonstrate faster inference, lower training memory, native integer kernels, double quantization or paged optimizers.

Across the main comparison and matched pilot, {verification['total_new_training_steps']:,} new training steps ran. The audit checked optimizer updates, shared initializations, frozen adapter bases and {verification['replayed_examples']} replayed example trajectories. The next experiment I would test is whether these learning and storage results persist across more seeds and under a predeclared change in physical dynamics or observation noise. Any expected robustness improvement remains a hypothesis; the results above are the measurements actually observed.
"""
    word_count = len(re.findall(r"\b[\w’'-]+\b", report))
    if not 500 <= word_count <= 800:
        raise ValueError(f"Report has {word_count} words")
    output = RESULTS / "PROJECT_WRITEUP.md"
    with output.open("x") as handle:
        handle.write(report)
    (RESULTS / "writeup-metadata.json").write_text(json.dumps({"word_count":word_count,"count_method":"regex word tokens including title and table"},indent=2)+"\n")
    print(f"Saved {output}; {word_count} words")


if __name__ == "__main__":
    main()
