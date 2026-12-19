"""Audit actual RL updates, saved models, rewards, and packed actor inference."""
import csv
import hashlib
import json
import math
import zipfile
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

from quant_policy import ExportedActor, NF4LoRALinear, QATLinear
from run_experiment import RESULTS, TEST_SEEDS, evaluate, hash_state, hashes, write_json


class BatchedExport:
    """Use SB3's batch-of-one convention to match FP32 operation ordering."""
    def __init__(self, path):
        self.actor = ExportedActor(path)

    def predict(self, observation, deterministic=True):
        action, _ = self.actor.predict(np.asarray(observation, dtype=np.float32)[None])
        return action[0], None


def check_episodes(data):
    assert len(data["episodes"]) == 50
    assert [row["seed"] for row in data["episodes"]] == TEST_SEEDS
    assert all(row["steps"] == 200 for row in data["episodes"])
    assert abs(np.mean([row["episode_return"] for row in data["episodes"]]) - data["mean_return"]) < 1e-9


def replay_examples(model, data):
    checked = 0
    for example in data["examples"]:
        env = gym.make("Pendulum-v1")
        observation, _ = env.reset(seed=example["seed"])
        total = 0.0
        for row in example["trace"]:
            np.testing.assert_array_equal(observation, row["observation"])
            action, _ = model.predict(observation, deterministic=True)
            np.testing.assert_array_equal(action, row["action"])
            # Verify simulator reward independently from its full precision state.
            theta, velocity = env.unwrapped.state
            normalized_angle = (theta + np.pi) % (2 * np.pi) - np.pi
            torque = np.clip(action, -2, 2)[0]
            expected_reward = -(normalized_angle**2 + 0.1 * velocity**2 + 0.001 * torque**2)
            observation, reward, terminated, truncated, _ = env.step(action)
            assert abs(float(expected_reward) - reward) < 1e-7
            np.testing.assert_array_equal(observation, row["next_observation"])
            assert reward == row["reward"]
            assert terminated == row["terminated"] and truncated == row["truncated"]
            total += reward
        assert total == example["episode_return"]
        env.close()
        checked += 1
    return checked


def main():
    torch.set_num_threads(1)
    protocol = json.loads((RESULTS / "protocol.json").read_text())
    assert protocol["source_sha256"] == hashes()
    rows, artifact_manifest = [], {}
    for path in sorted(RESULTS.glob("*/result.json")):
        directory = path.parent
        result = json.loads(path.read_text())
        assert result["source_sha256"] == hashes()
        before, after = [json.loads((directory / name).read_text()) for name in ["before.json", "after.json"]]
        check_episodes(before)
        check_episodes(after)
        for a, b in zip(before["episodes"], after["episodes"]):
            assert a["initial_observation"] == b["initial_observation"]
        initial = SAC.load(directory / "initial-policy.zip", device="cpu")
        final = SAC.load(directory / "final-policy.zip", device="cpu")
        assert final.num_timesteps == 20000
        assert final._n_updates - initial._n_updates == result["gradient_updates"]
        expected_updates = 19900 if result["start_training_steps"] == 0 else 15000
        assert result["gradient_updates"] == expected_updates
        assert result["actor_optimizer_steps"] == [expected_updates]
        assert sum(result["changed_actor_parameter_elements"].values()) > 0
        assert hash_state(final.critic) != hash_state(initial.critic)
        monitor = directory / "training.monitor.csv"
        with monitor.open() as handle:
            next(handle)  # Monitor metadata comment
            monitored = list(csv.DictReader(handle))
        actual_steps = sum(int(row["l"]) for row in monitored)
        assert actual_steps == result["additional_training_steps"]
        assert all(int(row["l"]) == 200 for row in monitored)
        if result["mode"] in ["fp32", "qat8", "qat4"]:
            common = SAC.load(RESULTS / f"common-initial-seed{result['seed']}.zip", device="cpu")
            assert hash_state(initial.actor) == hash_state(common.actor) == result["parent_actor_sha256"]
            assert hash_state(initial.critic) == hash_state(common.critic)
        else:
            assert result["inherited_replay_position"] == 5000
        if result["mode"] == "pilot_nf4_lora":
            assert hash_state(initial.actor, only_buffers=True) == hash_state(final.actor, only_buffers=True)
            assert all("lora_" in name for name, _ in final.actor.named_parameters())
            assert result["trainable_actor_parameters"] == 10280
        examples_checked = replay_examples(initial, before) + replay_examples(final, after)
        packed_path = directory / "actor-packed.zip"
        with zipfile.ZipFile(packed_path) as archive:
            metadata = json.loads(archive.read("metadata.json"))
            for layer in metadata["layers"]:
                if layer["kind"] in ["uniform", "nf4_lora"]:
                    import io
                    codes = np.load(io.BytesIO(archive.read(layer["prefix"] + "/codes.npy")), allow_pickle=False)
                    count = math.prod(layer["shape"])
                    expected_bytes = count if layer.get("bits") == 8 else (count + 1) // 2
                    assert codes.nbytes == expected_bytes
        packed = evaluate(BatchedExport(packed_path), TEST_SEEDS, traces=False)
        write_json(directory / "packed-evaluation.json", packed)
        return_errors = [abs(a["episode_return"] - b["episode_return"]) for a, b in zip(after["episodes"], packed["episodes"])]
        # Preserve any floating point implementation differences rather than hiding them.
        rows.append(dict(label=result["label"], training_steps_verified=actual_steps,
                         gradient_updates_verified=result["gradient_updates"],
                         replayed_examples=examples_checked,
                         packed_mean_return=packed["mean_return"], native_mean_return=after["mean_return"],
                         max_packed_episode_return_difference=max(return_errors),
                         max_export_action_difference=result["max_export_action_difference"]))
        for artifact in directory.iterdir():
            if artifact.is_file():
                artifact_manifest[str(artifact.relative_to(RESULTS))] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        print(json.dumps(rows[-1]), flush=True)
    assert len(rows) == 11
    pilot_initials = [SAC.load(RESULTS / name / "initial-policy.zip", device="cpu") for name in ["pilot_fp32", "pilot_nf4_lora"]]
    assert hash_state(pilot_initials[0].critic) == hash_state(pilot_initials[1].critic)
    assert hash_state(pilot_initials[0].critic_target) == hash_state(pilot_initials[1].critic_target)
    torch.testing.assert_close(pilot_initials[0].log_ent_coef, pilot_initials[1].log_ent_coef, rtol=0, atol=0)
    verification = dict(status="passed", rl_ran=True, conditions=11,
                        total_new_training_steps=sum(row["training_steps_verified"] for row in rows),
                        replayed_examples=sum(row["replayed_examples"] for row in rows),
                        reward_checked_at_every_replayed_transition=True,
                        final_packed_evaluation_episodes=550,
                        initial_and_final_native_evaluation_episodes=1100,
                        source_hashes_verified=hashes(), conditions_verified=rows)
    write_json(RESULTS / "verification.json", verification)
    write_json(RESULTS / "artifact-manifest.json", artifact_manifest)
    print(json.dumps({k:v for k,v in verification.items() if k != "conditions_verified"}), flush=True)


if __name__ == "__main__":
    main()
