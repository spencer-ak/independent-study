"""Evaluate untrained control policies; deliberately never call learn()."""

import hashlib
import json
import platform
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3 import PPO, SAC


ROOT = Path(__file__).resolve().parent
POLICY_SEEDS = [42, 101, 202]
EVALUATION_SEEDS = list(range(41000, 41010))


def digest(policy):
    result = hashlib.sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        result.update(name.encode())
        result.update(tensor.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def main():
    output = ROOT / "initial-policy-screen.json"
    if output.exists():
        raise FileExistsError(f"Preserving existing results: {output}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    results = []
    for env_id, algorithm in [
        ("Pendulum-v1", SAC),
        ("Acrobot-v1", PPO),
        ("MountainCar-v0", PPO),
    ]:
        runs = []
        for policy_seed in POLICY_SEEDS:
            train_env = gym.make(env_id)
            kwargs = {"buffer_size": 20000, "learning_rate": 0.001} if algorithm is SAC else {}
            model = algorithm("MlpPolicy", train_env, seed=policy_seed, device="cpu", **kwargs)
            before = digest(model.policy)
            evaluation_env = gym.make(env_id)
            episodes = []
            for evaluation_seed in EVALUATION_SEEDS:
                observation, _ = evaluation_env.reset(seed=evaluation_seed)
                initial_observation = observation.tolist()
                total_reward = 0.0
                steps = 0
                while True:
                    action, _ = model.predict(observation, deterministic=True)
                    observation, reward, terminated, truncated, _ = evaluation_env.step(action)
                    total_reward += float(reward)
                    steps += 1
                    if terminated or truncated:
                        break
                episodes.append({
                    "evaluation_seed": evaluation_seed,
                    "initial_observation": initial_observation,
                    "return": total_reward,
                    "steps": steps,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                })
            assert model.num_timesteps == 0
            assert before == digest(model.policy)
            runs.append({
                "policy_seed": policy_seed,
                "policy_sha256": before,
                "policy_parameter_count": sum(p.numel() for p in model.policy.parameters()),
                "training_steps": model.num_timesteps,
                "mean_return": float(np.mean([e["return"] for e in episodes])),
                "goal_reached_count": sum(e["terminated"] for e in episodes) if env_id != "Pendulum-v1" else None,
                "episodes": episodes,
            })
            evaluation_env.close()
            train_env.close()
        all_returns = [episode["return"] for run in runs for episode in run["episodes"]]
        results.append({
            "environment": env_id,
            "algorithm_policy_initialization": algorithm.__name__,
            "architecture": "SB3 default MlpPolicy (SAC: two 256-unit hidden layers; PPO: separate actor/critic with two 64-unit hidden layers)",
            "mean_return_across_30_episodes": float(np.mean(all_returns)),
            "mean_return_by_policy_seed": [run["mean_return"] for run in runs],
            "goal_reached_count": sum(run["goal_reached_count"] for run in runs) if env_id != "Pendulum-v1" else None,
            "runs": runs,
        })
        print(json.dumps({k: v for k, v in results[-1].items() if k != "runs"}), flush=True)
    payload = {
        "purpose": "Benchmark selection screening only; no RL training or quantization ran.",
        "evaluation_mode": "Deterministic actions from randomly initialized neural networks, not uniformly random actions.",
        "policy_seeds": POLICY_SEEDS,
        "evaluation_seeds": EVALUATION_SEEDS,
        "training_steps": 0,
        "caveat": "Three independent initial networks, ten paired evaluation starts each. Scores across different environments are not directly comparable. Pendulum has no terminal success condition.",
        "versions": {"python": platform.python_version(), "gymnasium": gym.__version__, "stable_baselines3": sb3.__version__, "torch": torch.__version__, "numpy": np.__version__},
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_seconds": time.perf_counter() - started,
        "results": results,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved {output}; no training ran.", flush=True)


if __name__ == "__main__":
    main()
