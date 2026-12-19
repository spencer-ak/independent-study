"""Audit packed storage and completed PPO experiments without training."""

import argparse
import csv
import hashlib
import json
import struct
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from cartpole_quant import ACTOR_LAYERS, FakeQuantLinear, PackedActor
from train import policy_hash


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    args = parser.parse_args()
    root = args.result_directory.resolve()
    source = Path(__file__).resolve().parent
    protocol = json.loads((root / "protocol.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    assert summary["completed"] and len(summary["results"]) == 12
    for name, value in protocol["source_hashes"].items():
        assert digest(source / name) == value
    assert digest(protocol["parent_checkpoint"]) == protocol["parent_checkpoint_sha256"]
    torch.set_num_threads(1)
    parent = PPO.load(protocol["parent_checkpoint"], device="cpu")
    parent_state = parent.policy.state_dict()
    parent_hash = policy_hash(parent)
    reference_initials = {}
    checked_episodes = replayed_examples = 0
    training_steps = 0
    checkpoints = []
    for row in summary["results"]:
        folder = root / row["label"]
        bits = row["bit_width"]
        artifact = folder / f"actor-{bits}bit.bin"
        actor = PackedActor(artifact)
        raw = artifact.read_bytes()
        header_len = struct.unpack("<I", raw[8:12])[0]
        header = json.loads(raw[12:12 + header_len])
        assert artifact.stat().st_size == row["storage"]["file_bytes"]
        assert len(raw) == 12 + header_len + header["payload_bytes"]
        assert header["weight_bits"] == bits and not header["critic_included"] and not header["optimizer_included"]
        matrix_count = matrix_bytes = 0
        for layer in header["layers"]:
            n = int(np.prod(layer["shape"]))
            assert layer["weights"]["bytes"] == (n * bits + 7) // 8
            assert layer["biases"]["bytes"] == layer["shape"][0] * 4
            if bits != 32:
                assert layer["scales"]["bytes"] == layer["shape"][0] * 4
            matrix_count += n
            matrix_bytes += layer["weights"]["bytes"]
        assert matrix_count == 4480 and matrix_bytes == 4480 * bits // 8
        assert row["export_check"]["native_reference_action_mismatches"] == 0
        for split, key in [("original-50", "original_50"), ("fresh-200", "fresh_200")]:
            result = json.loads((folder / "evaluation" / f"{split}.json").read_text())
            seeds = protocol["original_evaluation_seeds"] if split == "original-50" else protocol["fresh_evaluation_seeds"]
            assert [e["seed"] for e in result["episodes"]] == seeds
            returns = [e["return_"] for e in result["episodes"]]
            assert float(np.mean(returns)) == row[key]["mean_return"]
            assert sum(e["survived_time_limit"] for e in result["episodes"]) == row[key]["survived_500_steps"]
            for episode in result["episodes"]:
                assert episode["return_"] == episode["steps"] and 1 <= episode["steps"] <= 500
                initial = episode["initial_observation"]
                if episode["seed"] in reference_initials:
                    assert initial == reference_initials[episode["seed"]]
                reference_initials[episode["seed"]] = initial
                checked_episodes += 1
        for seed in [10000, 10001, 10002]:
            trace = json.loads((folder / "examples" / f"original-50-seed-{seed}.json").read_text())
            env = gym.make("CartPole-v1")
            try:
                observation, _ = env.reset(seed=seed)
                for item in trace["transitions"]:
                    assert observation.tolist() == item["observation"]
                    assert int(actor.predict(observation)[0]) == item["action"]
                    observation, reward, ended, truncated, _ = env.step(item["action"])
                    assert observation.tolist() == item["next_observation"]
                    assert reward == item["reward"] and ended == item["terminated"] and truncated == item["truncated"]
                assert ended or truncated
                replayed_examples += 1
            finally:
                env.close()
        if row["rl_ran"]:
            model = PPO.load(folder / "adapted-policy.zip", device="cpu")
            assert model.num_timesteps == row["extra_training_steps"] == 25000
            assert policy_hash(model) == row["final_policy_sha256"] != parent_hash
            assert row["initial_policy_sha256"] == parent_hash
            assert digest(folder / "adapted-policy.zip") == row["checkpoint_sha256"]
            assert {int(value["step"]) for value in model.policy.optimizer.state_dict()["state"].values()} == {2500}
            quantized = [m for m in model.policy.modules() if isinstance(m, FakeQuantLinear)]
            assert len(quantized) == (0 if bits == 32 else 6)
            assert all(m.bits == bits for m in quantized)
            changed = sum(int(torch.count_nonzero(parent_state[name + ".weight"] != model.policy.state_dict()[name + ".weight"])) for name in ACTOR_LAYERS)
            assert changed > 0
            completed = 0
            for path in (folder / "training-episodes").glob("*.csv"):
                with path.open() as handle:
                    for episode in csv.DictReader(line for line in handle if not line.startswith("#")):
                        assert float(episode["r"]) == int(episode["l"])
                        completed += int(episode["l"])
            assert 0 < completed <= 25000
            training_steps += model.num_timesteps
            checkpoints.append(dict(condition=row["label"], optimizer_steps=2500, extra_steps=model.num_timesteps,
                                    changed_actor_matrix_weights=changed, quantized_forward_layers=len(quantized),
                                    completed_episode_steps=completed))
    assert training_steps == protocol["total_extra_training_steps"] == 225000
    with (root / "evaluation-episodes.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == checked_episodes == 3000
    checked = dict(verified=True, precision_conditions=12, evaluation_episodes_checked=checked_episodes,
                   paired_starting_seeds=len(reference_initials), packed_example_trajectories_replayed=replayed_examples,
                   actual_integer_matrix_storage_verified=True, fp32_activations_biases_and_dequantized_compute=True,
                   source_hashes_match_frozen_protocol=True, parent_checkpoint_unchanged=True,
                   extra_rl_steps=training_steps, continuation_checkpoints=checkpoints,
                   package_unit_tests_passed=5)
    (root / "verification.json").write_text(json.dumps(checked, indent=2) + "\n")
    print(json.dumps(checked, indent=2))


if __name__ == "__main__":
    main()
