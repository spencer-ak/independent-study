# CartPole PPO training

The follow-up [quantization and RL write-up](results/2026-11-05-quantization-rl/PROJECT_WRITEUP.md) compares actual packed FP32, 8-bit and 4-bit actors, then runs matched PPO continuation experiments. Four-bit storage shrank by 79.0% while retaining 199/200 successes on new starts. Additional quantization-aware PPO did not reliably improve performance. [All results](results/2026-11-05-quantization-rl/results-table.md), [three annotated outputs](results/2026-11-05-quantization-rl/annotated-outputs.md), [figure](results/2026-11-05-quantization-rl/quantization-results.png).

Completed run: [results and three annotated examples](results/2026-11-05-25000-seed42/RESULTS.md), [trained checkpoint](results/2026-11-05-25000-seed42/ppo-cartpole-25000.zip), [learning figure](results/2026-11-05-25000-seed42/learning-results.png). Mean return rose from 100.96 to 500.00 across the same 50 evaluation starts. All 50 final episodes reached the 500-step limit. RL ran for exactly 25,000 training steps using one training seed.

This experiment trains a randomly initialized neural policy with PPO for exactly 25,000 CartPole environment steps on CPU. It is separate from the maritime Qwen evaluation. It does not use LLM-written weights or quantization.

From the repository root, use Python 3.11 with the dependencies in `cartpole-ppo/requirements-lock.txt`.

```sh
cd cartpole-ppo
python -u train.py --output-dir results/my-run
```

Choose a fresh output directory each time. Four environments each collect 250 steps per rollout, and PPO performs 25 rollouts. This avoids the overshoot that a 25,000-step request can produce with larger rollout defaults. The actor and critic each have two 64-unit tanh hidden layers.

Before/after evaluation uses the same 50 fixed starting seeds and deterministic actions. Intermediate learning-curve measurements use ten different seeds and do not select the checkpoint. Training uses one seed, 42; evaluation episodes do not substitute for repeated training runs. Three paired example traces use the first three prespecified evaluation seeds rather than selecting the best episodes afterward.

Results contain the final model checkpoint, actual step count, weight hashes, package versions, the PPO training curve, evaluation episodes and full example transitions. The final saved checkpoint is reloaded and checked before final evaluation.

Sources: [Stable Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html), [Gymnasium CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/).

## Reproduce the quantization and RL follow-up

```sh
python -m unittest test_quantization -v
python -u quantization_experiment.py --output-dir results/my-quantization-run
python analyze_quantization.py results/my-quantization-run
python verify_quantization.py results/my-quantization-run
```

The experiment starts from the saved 25,000-step checkpoint. It runs three adaptation seeds for each of FP32, 8-bit and 4-bit, with exactly 25,000 additional training steps per run (225,000 additional steps total). Every continuation starts with the same parent weights and a fresh Adam optimizer. Both actor and critic matrices use per-output-neuron fake quantization in low-bit training; biases, activations, master weights and optimizer state remain FP32. The integer ranges are −127 to 127 and −7 to 7, with scales recomputed from each current weight row. No best-checkpoint or best-seed selection is performed.

`cartpole_quant.py` provides the PPO-compatible policy class and the actor-only binary file format. Four-bit weights are physically packed two per byte; eight-bit weights occupy one byte each. Scales, FP32 biases and architecture metadata are included in the file comparison. `PackedActor(path).predict(observation)` loads a packed actor for reference inference. It unpacks to floating-point tensors: this is a storage and behavioral-fidelity experiment, not an optimized integer-kernel speed benchmark. To load a quantization-aware PPO checkpoint, run from this directory so its custom `cartpole_quant` policy class is importable.

The full report, per-condition results, 3,000 episode records, 36 replay-checked example traces and verification are retained in the result directory. The 200 additional evaluation seeds and three adaptation seeds were fixed in `protocol.json` before the experiment. All continuation seeds share one original model; they are not independent from-scratch replications. Source and parent-checkpoint hashes are preserved.

Quantization implementation reference: [PyTorch 2.14 per-channel fake quantization](https://docs.pytorch.org/docs/2.14/generated/torch.fake_quantize_per_channel_affine.html). Figure methods and software attribution follow the Scientific Agent Skills reference below.

The learning figure follows the scientific-visualization skill from Scientific Agent Skills. Software reference: Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065), current record checked 2026-11-05 (v2). The skill guides presentation; it does not validate the RL result.
