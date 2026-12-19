"""One reproducible, exactly 25,000-step CartPole PPO run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

TRAIN_SEED = 42
EVALUATION_SEEDS = list(range(10_000, 10_050))
CURVE_SEEDS = list(range(20_000, 20_010))
EXAMPLE_SEEDS = EVALUATION_SEEDS[:3]
TOTAL_STEPS = 25_000
CONFIG = dict(n_steps=250, batch_size=100, n_epochs=10, learning_rate=0.0003,
              gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
              vf_coef=0.5, max_grad_norm=0.5, normalize_advantage=True)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def policy_hash(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.policy.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluate(model, seeds, folder, phase, keep_examples=False):
    env = gym.make("CartPole-v1")
    episodes = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            initial = observation.tolist()
            total, count = 0.0, 0
            records = []
            terminated = truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                before = observation.tolist()
                observation, reward, terminated, truncated, _ = env.step(int(action))
                assert reward == 1.0, "Unexpected CartPole reward variant"
                count += 1
                total += float(reward)
                if keep_examples and seed in EXAMPLE_SEEDS:
                    records.append(dict(step=count, observation=before, action=int(action),
                                        reward=float(reward), next_observation=observation.tolist(),
                                        terminated=bool(terminated), truncated=bool(truncated)))
            assert total == count and 1 <= count <= 500
            episode = dict(seed=seed, return_=total, steps=count, initial_observation=initial,
                           final_observation=observation.tolist(), terminated=bool(terminated),
                           truncated=bool(truncated), survived_time_limit=bool(truncated and not terminated))
            episodes.append(episode)
            if records:
                save_json(folder / "examples" / f"{phase}-seed-{seed}.json", dict(phase=phase, **episode, transitions=records))
    finally:
        env.close()
    returns = [e["return_"] for e in episodes]
    result = dict(phase=phase, episodes=episodes, episode_count=len(episodes),
                  mean_return=float(np.mean(returns)), sd_return=float(np.std(returns, ddof=1)),
                  median_return=float(np.median(returns)), min_return=min(returns), max_return=max(returns),
                  survived_500_steps=sum(e["survived_time_limit"] for e in episodes),
                  environment_steps=sum(e["steps"] for e in episodes))
    save_json(folder / "evaluation" / f"{phase}.json", result)
    return result


class Progress(BaseCallback):
    def __init__(self, folder, curve):
        super().__init__()
        self.folder, self.curve = folder, curve
        self.evaluation_seconds = 0.0

    def _on_step(self):
        if self.num_timesteps % 1000 == 0:
            print(json.dumps(dict(collected_training_steps=self.num_timesteps, target=TOTAL_STEPS)), flush=True)
        return True

    def _on_rollout_start(self):
        # At this hook the preceding rollout's PPO update is already complete.
        if self.num_timesteps in {5000, 10000, 15000, 20000}:
            start = time.perf_counter()
            result = evaluate(self.model, CURVE_SEEDS, self.folder, f"curve-{self.num_timesteps}")
            self.evaluation_seconds += time.perf_counter() - start
            self.curve.append(dict(training_steps=self.num_timesteps, **result))
            save_json(self.folder / "learning-curve.json", self.curve)
            print(json.dumps(dict(training_steps=self.num_timesteps, curve_mean_return=result["mean_return"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args()
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    packages = {p: importlib.metadata.version(p) for p in ["torch", "numpy", "gymnasium", "stable-baselines3", "matplotlib"]}
    protocol = dict(environment="CartPole-v1", requested_training_steps=TOTAL_STEPS,
                    training_seed=TRAIN_SEED, number_training_environments=4,
                    evaluation_seeds=EVALUATION_SEEDS, learning_curve_seeds=CURVE_SEEDS,
                    example_seeds=EXAMPLE_SEEDS, deterministic_evaluation=True,
                    actor_hidden_layers=[64, 64], critic_hidden_layers=[64, 64], activation="tanh",
                    algorithm="PPO", configuration=CONFIG, device="cpu", torch_threads=1,
                    packages=packages, python=platform.python_version(), platform=platform.platform(),
                    started_utc=datetime.now(timezone.utc).isoformat(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    model_selection="Final 25,000-step checkpoint; no best-checkpoint selection or early stopping",
                    training_budget_note="250 steps x 4 environments x 25 rollouts = exactly 25,000; evaluation steps excluded",
                    scope="One training seed; evaluation episodes are not independent training runs; random initialization, no LLM-authored weights or quantization")
    save_json(folder / "protocol.json", protocol)
    train_env = make_vec_env("CartPole-v1", n_envs=4, seed=TRAIN_SEED, monitor_dir=str(folder / "training-episodes"))
    try:
        model = PPO("MlpPolicy", train_env, seed=TRAIN_SEED, device="cpu", verbose=0,
                    policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])), **CONFIG)
        model.set_logger(configure(str(folder / "training-log"), ["csv"]))
        initial_hash = policy_hash(model)
        model.save(folder / "initial-policy")
        before = evaluate(model, EVALUATION_SEEDS, folder, "before", keep_examples=True)
        initial_curve = evaluate(model, CURVE_SEEDS, folder, "curve-0")
        assert policy_hash(model) == initial_hash, "Evaluation modified weights"
        curve = [dict(training_steps=0, **initial_curve)]
        save_json(folder / "learning-curve.json", curve)
        print(json.dumps(dict(phase="before", mean_return=before["mean_return"], episodes=len(EVALUATION_SEEDS))), flush=True)
        callback = Progress(folder, curve)
        start = time.perf_counter()
        model.learn(total_timesteps=TOTAL_STEPS, callback=callback, log_interval=1, progress_bar=False)
        learn_seconds = time.perf_counter() - start
        assert model.num_timesteps == TOTAL_STEPS
        trained_hash = policy_hash(model)
        assert initial_hash != trained_hash, "Policy weights did not change"
        assert model._n_updates > 0 and model.policy.optimizer.state_dict()["state"]
        model.save(folder / "ppo-cartpole-25000")
        # Evaluate the saved artifact, rather than only the model left in memory.
        loaded = PPO.load(folder / "ppo-cartpole-25000.zip", device="cpu")
        assert policy_hash(loaded) == trained_hash
        after = evaluate(loaded, EVALUATION_SEEDS, folder, "after", keep_examples=True)
        final_curve = evaluate(loaded, CURVE_SEEDS, folder, "curve-25000")
        curve.append(dict(training_steps=TOTAL_STEPS, **final_curve))
        save_json(folder / "learning-curve.json", curve)
        for old, new in zip(before["episodes"], after["episodes"]):
            assert old["seed"] == new["seed"] and old["initial_observation"] == new["initial_observation"]
        with (folder / "evaluation-episodes.csv").open("w", newline="") as handle:
            fields = ["phase", "seed", "return_", "steps", "terminated", "truncated", "survived_time_limit"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for result in [before, after]:
                for episode in result["episodes"]:
                    writer.writerow({"phase": result["phase"], **{key: episode[key] for key in fields[1:]}})
        summary = dict(rl_ran=True, actual_training_steps=model.num_timesteps,
                       training_seed=TRAIN_SEED, evaluation_episodes_per_condition=len(EVALUATION_SEEDS),
                       before={k: v for k, v in before.items() if k != "episodes"},
                       after={k: v for k, v in after.items() if k != "episodes"},
                       learn_wall_seconds_including_curve_evaluations=learn_seconds,
                       intermediate_curve_evaluation_seconds=callback.evaluation_seconds,
                       policy_initial_sha256=initial_hash, policy_final_sha256=trained_hash,
                       weights_changed=True, checkpoint_reload_verified=True,
                       optimizer_epoch_updates=model._n_updates,
                       policy_parameters=sum(t.numel() for t in model.policy.parameters()),
                       checkpoint_bytes=(folder / "ppo-cartpole-25000.zip").stat().st_size,
                       finished_utc=datetime.now(timezone.utc).isoformat())
        save_json(folder / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        train_env.close()


if __name__ == "__main__":
    main()
