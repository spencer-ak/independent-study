# Pendulum: learning with quantized policy weights

This experiment trains small SAC neural controllers, not language models. It compares FP32, actor-only 8-bit quantization-aware training (QAT), and actor-only 4-bit QAT from shared initial weights. A separate pilot fine-tunes an early checkpoint using frozen NF4 weights and low-rank adapters.

Results are saved under `results/2026-11-05-sac-quantization/`. Open `PROJECT_WRITEUP.md` there for the study report, `RESULTS.md` for all seed-level numbers, and `annotated-outputs.md` for three paired examples. `protocol.json` records the design, versions, seeds, sources and frozen training-code hashes. `verification.json` records the audit. Raw per-episode results, trajectories, model checkpoints and packed actor files are retained.

## Run and inspect

Run the unit tests from this directory. For a full training run and audit, use a fresh copy of the project without the saved `results/` directory. The audit uses initial policies and intermediate checkpoints created during training.

```bash
python -m unittest -v test_quant_policy
python -u run_experiment.py --all
python -u verify_experiment.py
python analyze_results.py
```

Training skips completed runs and refuses to overwrite an incomplete run. The protocol rejects changes to frozen training sources. Preserve existing results and choose a new output directory in a copied script for a separate replication. Figure exports also refuse implicit overwrites. Verification reconstructs `packed-evaluation.json` and its audit files; it does not retrain models.

For a new environment, install the exact versions in `requirements-lock.txt` with Python 3.11. The plotting script additionally imports the local Scientific Visualization skill's style and export helpers from the path declared in that script; these helpers are not needed to train, evaluate or load a model.

Load a trained model from this directory so its custom policy class can be imported:

```python
import gymnasium as gym
from stable_baselines3 import SAC
import quant_policy

model = SAC.load("results/2026-11-05-sac-quantization/qat4-seed42/final-policy.zip", device="cpu")
env = gym.make("Pendulum-v1")
observation, _ = env.reset(seed=43000)
for step in range(200):
    action, _ = model.predict(observation, deterministic=True)
    observation, reward, terminated, truncated, _ = env.step(action)
    if terminated or truncated:
        break
env.close()
```

`verify_experiment.BatchedExport` loads `actor-packed.zip` without the critic or optimizer and uses SB3's batch-of-one convention for matching floating point operation ordering. Its `predict` method can replace the trained model's `predict` in the example. Both paths compute in FP32.

## What the comparison measures

Each main precision has three independently initialized training seeds: 42, 101 and 202. Within a seed, all three precisions share exactly the same FP32 master initialization for actor and critics. Every run receives 20,000 environment steps, a 20,000-transition replay buffer, learning rate 0.001, and otherwise the specified SAC defaults. A single CPU thread is used in each of two independent worker processes. The replay size is capped at the complete training budget rather than SB3's larger default; it does not overwrite any transition before this experiment ends.

The actor has two 256-unit ReLU hidden layers plus mean and log-standard-deviation heads. It chooses a continuous torque from −2 to +2. Critics, optimizer states, biases and activations stay FP32 in the main comparison. QAT uses symmetric integer grids with one detached absmax scale per output row and straight-through gradients; FP32 master parameters remain trainable. All conditions use FP32 matrix multiplication. Packed files demonstrate actor storage reductions, not native integer execution, latency gains or training memory savings.

Evaluation uses deterministic actions on 50 fixed physical starts, before and after training. Curves use a separate ten fixed starts at steps 0, 5,000, 10,000, 15,000 and 20,000. Evaluation preserves training random-number states. Final checkpoints are used, with no best-checkpoint or best-seed selection. The main SD is across three training-seed means, not across 150 independent models. Test results were not used to tune training.

The separate NF4 + LoRA pilot inherits the FP32 seed-42 checkpoint after 5,000 steps, including its replay, critics, target critics and entropy coefficient. Two arms then receive 15,000 additional steps with continuation seed 404 and fresh optimizers: full FP32 actor updates, or rank-8/alpha-16 adapters on all four frozen NF4 actor linear layers. Both keep fully trainable FP32 critics. This tests a fine-tuning mechanism; it is not directly interchangeable with a from-scratch result. It has only one parent and one adaptation seed, and it does not isolate the separate effects of NF4 quantization and restricting updates to adapters.

NF4 uses the standard 16-level codebook, block size 64, and FP32 absmax scales. The CPU reference omits double quantization and paged optimizers from the original QLoRA work. A frozen dequantized FP32 weight buffer is retained for computation. Adapter matrices remain FP32 and are stored alongside packed base codes. Consequently no runtime memory advantage is claimed here. The verification checks that base codes, scales, biases and dequantized values remain unchanged while adapters receive actual optimizer updates.

## Sources and visualization reference

- [Gymnasium Pendulum specification](https://gymnasium.farama.org/environments/classic_control/pendulum/).
- [RL Baselines3 Zoo SAC configuration](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/sac.yml): Pendulum, 20,000 steps, learning rate 0.001.
- [Stable Baselines3 SAC documentation](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html).
- Dettmers, Pagnoni, Holtzman and Zettlemoyer (2023), [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314).
- [Official bitsandbytes NF4 reference](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/bitsandbytes/functional.py).
- The Scientific Visualization skill contributed figure design, export provenance, accessibility checks and inspection. Reference: Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065), current arXiv version v2, verified 2026-11-05.
