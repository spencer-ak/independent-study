"""Evaluate packed weight precision and run matched PPO continuation experiments."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from cartpole_quant import PackedActor, QuantizedActorCriticPolicy, export_actor, replace_linears
from train import CONFIG, CURVE_SEEDS, EVALUATION_SEEDS, evaluate, policy_hash, save_json

ROOT = Path(__file__).resolve().parent
PARENT = ROOT / "results/2026-11-05-25000-seed42"
FRESH_SEEDS = list(range(30_000, 30_200))
ADAPTATION_SEEDS = [101, 202, 303]
ADAPTATION_STEPS = 25_000


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compact(result):
    return {key: value for key, value in result.items() if key != "episodes"}


def check_export(model, actor, bits, probes):
    reference = copy.deepcopy(model.policy)
    if bits != 32:
        replace_linears(reference, bits)
    with torch.inference_mode():
        features = reference.extract_features(torch.from_numpy(probes))
        logits = reference.action_net(reference.mlp_extractor.forward_actor(features))
    packed_logits = actor.logits(probes)
    torch.testing.assert_close(packed_logits, logits, atol=1e-6, rtol=1e-5)
    native_actions = reference.predict(probes, deterministic=True)[0]
    packed_actions = actor.predict(probes)[0]
    assert np.array_equal(native_actions, packed_actions), "Packed export changed reference actions"
    return dict(probe_count=len(probes), native_reference_action_mismatches=0,
                maximum_logit_error=float((packed_logits - logits).abs().max()))


def score_actor(model, folder, bits, probes, base_actions):
    artifact = folder / f"actor-{bits}bit.bin"
    storage = export_actor(model, artifact, bits)
    actor = PackedActor(artifact)
    export_check = check_export(model, actor, bits, probes)
    original = evaluate(actor, EVALUATION_SEEDS, folder, "original-50", keep_examples=True)
    fresh = evaluate(actor, FRESH_SEEDS, folder, "fresh-200")
    disagreements = int(np.count_nonzero(actor.predict(probes)[0] != base_actions))
    return dict(storage=storage, export_check=export_check,
                original_50=compact(original), fresh_200=compact(fresh),
                action_disagreements_with_parent=disagreements,
                action_disagreement_fraction=disagreements / len(probes))


class AdaptationProgress(BaseCallback):
    def __init__(self, folder, label, curve):
        super().__init__()
        self.folder, self.label, self.curve = folder, label, curve

    def _on_step(self):
        if self.num_timesteps % 5000 == 0:
            print(json.dumps(dict(run=self.label, collected_adaptation_steps=self.num_timesteps)), flush=True)
        return True

    def _on_rollout_start(self):
        if self.num_timesteps in {5000, 10000, 15000, 20000}:
            result = evaluate(self.model, CURVE_SEEDS, self.folder, f"curve-{self.num_timesteps}")
            self.curve.append(dict(adaptation_steps=self.num_timesteps, **result))
            save_json(self.folder / "learning-curve.json", self.curve)


def train_continuation(base, root, bits, seed, probes, base_actions):
    label = f"continue-{bits}bit-seed-{seed}"
    folder = root / label
    folder.mkdir()
    env = make_vec_env("CartPole-v1", n_envs=4, seed=seed, monitor_dir=str(folder / "training-episodes"))
    try:
        policy = "MlpPolicy" if bits == 32 else QuantizedActorCriticPolicy
        policy_kwargs = dict(net_arch=dict(pi=[64, 64], vf=[64, 64]))
        if bits != 32:
            policy_kwargs["weight_bits"] = bits
        config = {**CONFIG, "learning_rate": 0.0001}
        model = PPO(policy, env, seed=seed, device="cpu", verbose=0, policy_kwargs=policy_kwargs, **config)
        model.policy.load_state_dict(base.policy.state_dict(), strict=True)
        model.set_random_seed(seed)
        initial_hash = policy_hash(model)
        assert initial_hash == policy_hash(base)
        assert not model.policy.optimizer.state_dict()["state"], "Expected fresh, matched optimizers"
        optimized = {id(p) for group in model.policy.optimizer.param_groups for p in group["params"]}
        assert optimized == {id(p) for p in model.policy.parameters()}
        model.set_logger(configure(str(folder / "training-log"), ["csv"]))
        model.save(folder / "start-policy")
        curve_zero = evaluate(model, CURVE_SEEDS, folder, "curve-0")
        curve = [dict(adaptation_steps=0, **curve_zero)]
        save_json(folder / "learning-curve.json", curve)
        start = time.perf_counter()
        model.learn(total_timesteps=ADAPTATION_STEPS, callback=AdaptationProgress(folder, label, curve), progress_bar=False)
        elapsed = time.perf_counter() - start
        assert model.num_timesteps == ADAPTATION_STEPS and policy_hash(model) != initial_hash
        optimizer_steps = {int(value["step"]) for value in model.policy.optimizer.state_dict()["state"].values()}
        assert optimizer_steps == {2500}
        model.save(folder / "adapted-policy")
        loaded = PPO.load(folder / "adapted-policy.zip", device="cpu")
        assert policy_hash(loaded) == policy_hash(model)
        curve_final = evaluate(loaded, CURVE_SEEDS, folder, "curve-25000")
        curve.append(dict(adaptation_steps=ADAPTATION_STEPS, **curve_final))
        save_json(folder / "learning-curve.json", curve)
        scored = score_actor(loaded, folder, bits, probes, base_actions)
        result = dict(label=label, bit_width=bits, adaptation_seed=seed, rl_ran=True,
                      extra_training_steps=model.num_timesteps, parent_training_steps=25_000,
                      learn_seconds_including_curve_checks=elapsed, initial_policy_sha256=initial_hash,
                      final_policy_sha256=policy_hash(model), checkpoint_sha256=digest(folder / "adapted-policy.zip"),
                      optimizer_steps_per_parameter=2500, **scored)
        save_json(folder / "result.json", result)
        print(json.dumps(dict(completed=label, original_mean=result["original_50"]["mean_return"],
                              fresh_mean=result["fresh_200"]["mean_return"], seconds=round(elapsed, 3))), flush=True)
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    parent_checkpoint = PARENT / "ppo-cartpole-25000.zip"
    original_digest = digest(parent_checkpoint)
    assert original_digest == json.loads((PARENT / "verification.json").read_text())["final_checkpoint_sha256"]
    protocol = dict(started_utc=datetime.now(timezone.utc).isoformat(), parent_checkpoint=str(parent_checkpoint),
                    parent_checkpoint_sha256=original_digest, parent_training_seed=42,
                    parent_training_steps=25_000, post_training_precisions=[32, 8, 4],
                    continuation_precisions=[32, 8, 4], adaptation_seeds=ADAPTATION_SEEDS,
                    extra_steps_per_run=ADAPTATION_STEPS, total_extra_training_steps=225_000,
                    training_config={**CONFIG, "learning_rate": 0.0001}, n_envs=4,
                    original_evaluation_seeds=EVALUATION_SEEDS, fresh_evaluation_seeds=FRESH_SEEDS,
                    development_curve_seeds=CURVE_SEEDS, deterministic_evaluation=True,
                    quantization="Symmetric per-output-neuron weight quantization, signed ranges [-127,127] or [-7,7]; dynamic scales from current row maximum absolute weight; FP32 biases and activations",
                    quantization_aware_training="PPO actor and critic forward passes use torch.fake_quantize_per_channel_affine; FP32 master weights and optimizer, straight-through gradients",
                    continuation_control="All branches copy the same parent actor/critic weights and use fresh Adam optimizers; same additional PPO budget and learning rate",
                    model_selection="Final checkpoints only; no early stopping, no best-seed selection, no tuning using evaluation results",
                    deployment="Actual packed actor-only binary files; reference inference unpacks weights to FP32, so no integer-kernel speed or runtime-memory claim",
                    storage_comparison="Same actor layers/biases; includes scales and metadata; excludes critic and optimizer for every precision",
                    replication="Three adaptation seeds share one original trained checkpoint; not three independent from-scratch experiments",
                    source_hashes={name: digest(ROOT / name) for name in ["cartpole_quant.py", "quantization_experiment.py", "train.py"]},
                    packages={name: importlib.metadata.version(name) for name in ["torch", "numpy", "gymnasium", "stable-baselines3"]})
    save_json(root / "protocol.json", protocol)
    base = PPO.load(parent_checkpoint, device="cpu")
    parent_hash = policy_hash(base)
    probes = np.array([step["observation"] for seed in [10_000, 10_001, 10_002]
                       for step in json.loads((PARENT / "examples" / f"after-seed-{seed}.json").read_text())["transitions"]], dtype=np.float32)
    np.save(root / "probe-observations.npy", probes)
    base_actions = base.predict(probes, deterministic=True)[0]
    results = []
    for bits in [32, 8, 4]:
        label = f"post-training-{bits}bit"
        folder = root / label
        folder.mkdir()
        scored = score_actor(base, folder, bits, probes, base_actions)
        result = dict(label=label, bit_width=bits, adaptation_seed=None, rl_ran=False,
                      extra_training_steps=0, parent_training_steps=25_000, **scored)
        save_json(folder / "result.json", result)
        results.append(result)
        save_json(root / "partial-results.json", results)
        print(json.dumps(dict(completed=label, original_mean=result["original_50"]["mean_return"],
                              fresh_mean=result["fresh_200"]["mean_return"], file_bytes=result["storage"]["file_bytes"])), flush=True)
    for seed_index, seed in enumerate(ADAPTATION_SEEDS):
        order = [32, 8, 4] if seed_index % 2 == 0 else [4, 8, 32]
        for bits in order:
            results.append(train_continuation(base, root, bits, seed, probes, base_actions))
            save_json(root / "partial-results.json", results)
    assert policy_hash(base) == parent_hash and digest(parent_checkpoint) == original_digest
    assert sum(row["extra_training_steps"] for row in results) == 225_000
    with (root / "evaluation-episodes.csv").open("w", newline="") as output:
        fields = ["condition", "bits", "adaptation_seed", "split", "episode_seed", "return", "steps", "survived_time_limit"]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in results:
            for split in ["original-50", "fresh-200"]:
                evaluated = json.loads((root / row["label"] / "evaluation" / f"{split}.json").read_text())
                for episode in evaluated["episodes"]:
                    writer.writerow({"condition": row["label"], "bits": row["bit_width"], "adaptation_seed": row["adaptation_seed"],
                                     "split": split, "episode_seed": episode["seed"], "return": episode["return_"],
                                     "steps": episode["steps"], "survived_time_limit": episode["survived_time_limit"]})
    save_json(root / "summary.json", dict(rl_ran=True, completed=True, new_training_runs=9,
                                         total_extra_training_steps=225_000, results=results,
                                         parent_checkpoint_unchanged=True, finished_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(completed=str(root), training_runs=9, extra_training_steps=225_000)), flush=True)


if __name__ == "__main__":
    main()
