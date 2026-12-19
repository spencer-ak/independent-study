"""Check completed artifacts and replay examples; never performs training."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image
from stable_baselines3 import PPO

from train import policy_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    args = parser.parse_args()
    folder = args.result_directory
    protocol = json.loads((folder / "protocol.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    assert hashlib.sha256(Path(__file__).with_name("train.py").read_bytes()).hexdigest() == protocol["script_sha256"]
    torch.set_num_threads(1)
    initial = PPO.load(folder / "initial-policy.zip", device="cpu")
    final = PPO.load(folder / "ppo-cartpole-25000.zip", device="cpu")
    assert initial.num_timesteps == 0 and final.num_timesteps == summary["actual_training_steps"] == 25_000
    assert policy_hash(initial) == summary["policy_initial_sha256"]
    assert policy_hash(final) == summary["policy_final_sha256"]
    initial_state, final_state = initial.policy.state_dict(), final.policy.state_dict()
    changed_actor_weights = sum(int(torch.count_nonzero(initial_state[k] != final_state[k])) for k in initial_state
                               if k.startswith(("mlp_extractor.policy_net.", "action_net.")))
    assert changed_actor_weights > 0
    steps = {int(value["step"]) for value in final.policy.optimizer.state_dict()["state"].values()}
    assert steps == {2500}, steps
    evaluations = {}
    for phase in ["before", "after"]:
        result = json.loads((folder / "evaluation" / f"{phase}.json").read_text())
        assert [e["seed"] for e in result["episodes"]] == protocol["evaluation_seeds"]
        assert all(e["return_"] == e["steps"] for e in result["episodes"])
        assert float(np.mean([e["return_"] for e in result["episodes"]])) == summary[phase]["mean_return"]
        evaluations[phase] = result
    for before, after in zip(evaluations["before"]["episodes"], evaluations["after"]["episodes"]):
        assert before["initial_observation"] == after["initial_observation"]
    replayed = 0
    for phase, model in [("before", initial), ("after", final)]:
        for seed in protocol["example_seeds"]:
            trace = json.loads((folder / "examples" / f"{phase}-seed-{seed}.json").read_text())
            env = gym.make("CartPole-v1")
            try:
                observation, _ = env.reset(seed=seed)
                for row in trace["transitions"]:
                    assert observation.tolist() == row["observation"]
                    action, _ = model.predict(observation, deterministic=True)
                    assert int(action) == row["action"]
                    observation, reward, terminated, truncated, _ = env.step(int(action))
                    assert observation.tolist() == row["next_observation"] and reward == row["reward"]
                    assert terminated == row["terminated"] and truncated == row["truncated"]
                assert len(trace["transitions"]) == trace["steps"] and (terminated or truncated)
                replayed += 1
            finally:
                env.close()
    completed_training_steps = 0
    completed_training_episodes = 0
    for path in (folder / "training-episodes").glob("*.csv"):
        with path.open() as handle:
            rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
        for row in rows:
            assert float(row["r"]) == int(row["l"])
            completed_training_steps += int(row["l"])
            completed_training_episodes += 1
    assert 0 < completed_training_steps <= 25_000
    figure = folder / "learning-results.png"
    with Image.open(figure) as picture:
        picture.load()
        assert picture.size == (1800, 800)
        if picture.mode == "RGBA":
            assert picture.getchannel("A").getextrema() == (255, 255)
        image_metadata = dict(size_pixels=picture.size, mode=picture.mode, dpi=picture.info.get("dpi"))
    verification = dict(exact_training_steps=25_000, optimizer_steps_per_parameter=2500,
                        policy_actor_weights_changed=changed_actor_weights,
                        checkpoint_hashes_and_step_counts_verified=True,
                        evaluation_episodes_per_condition=50, identical_paired_initial_states=True,
                        example_trajectories_replayed_exactly=replayed,
                        completed_training_episodes=completed_training_episodes,
                        steps_in_completed_training_episodes=completed_training_steps,
                        steps_in_unfinished_training_episodes=25_000 - completed_training_steps,
                        figure_metadata=image_metadata,
                        final_checkpoint_sha256=hashlib.sha256((folder / "ppo-cartpole-25000.zip").read_bytes()).hexdigest(),
                        rl_ran=True, one_training_seed=True)
    (folder / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
