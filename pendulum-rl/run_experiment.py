"""Fixed-budget Pendulum SAC experiment; run --all after the unit checks."""
import argparse
import concurrent.futures
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from quant_policy import ExportedActor, NF4LoRALinear, QuantSACPolicy, export_actor, replace_actor_layers

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "2026-11-05-sac-quantization"
SEEDS = [42, 101, 202]
TEST_SEEDS = list(range(43000, 43050))
CURVE_SEEDS = list(range(42000, 42010))
MODES = ["fp32", "qat8", "qat4"]
CHECKPOINTS = [0, 5000, 10000, 15000, 20000]
BASE_KWARGS = dict(learning_rate=0.001, buffer_size=20000, learning_starts=100,
                   batch_size=256, tau=0.005, gamma=0.99, train_freq=1,
                   gradient_steps=1, ent_coef="auto", target_update_interval=1,
                   policy_kwargs=dict(net_arch=[256, 256]), device="cpu")


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def hash_state(module, only_buffers=False):
    digest = hashlib.sha256()
    items = module.named_buffers() if only_buffers else module.state_dict().items()
    for name, tensor in sorted(items):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ["quant_policy.py", "run_experiment.py", "test_quant_policy.py"]}


def evaluate(predictor, seeds, traces=False):
    # Keep evaluation from changing subsequent stochastic training draws.
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = gym.make("Pendulum-v1")
    episodes, examples = [], []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            initial = obs.tolist()
            total, upright, steps = 0.0, 0, 0
            trace = []
            while True:
                action, _ = predictor.predict(obs, deterministic=True)
                theta = float(np.arctan2(obs[1], obs[0]))
                velocity = float(obs[2])
                next_obs, reward, terminated, truncated, _ = env.step(action)
                # Independent check using simulator's full precision pre-step state
                # is performed in the verifier, not float32 observation rounding.
                if abs(theta) <= np.pi / 12 and abs(velocity) <= 1:
                    upright += 1
                if traces and seed in TEST_SEEDS[:3]:
                    trace.append(dict(observation=obs.tolist(), action=np.asarray(action).tolist(),
                                      reward=float(reward), next_observation=next_obs.tolist(),
                                      terminated=bool(terminated), truncated=bool(truncated)))
                total += float(reward)
                steps += 1
                obs = next_obs
                if terminated or truncated:
                    break
            episodes.append(dict(seed=seed, initial_observation=initial, episode_return=total,
                                 steps=steps, upright_fraction=upright / steps))
            if trace:
                examples.append(dict(seed=seed, episode_return=total, trace=trace))
    finally:
        env.close()
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
    return dict(mean_return=float(np.mean([e["episode_return"] for e in episodes])),
                mean_upright_fraction=float(np.mean([e["upright_fraction"] for e in episodes])),
                episode_sd=float(np.std([e["episode_return"] for e in episodes], ddof=1)),
                episodes=episodes, examples=examples)


def make_model(env, seed, mode="fp32"):
    kwargs = {**BASE_KWARGS, "policy_kwargs": {**BASE_KWARGS["policy_kwargs"], "quant_mode": mode,
                                              "lora_rank": 8, "lora_alpha": 16}}
    return SAC(QuantSACPolicy, env, seed=seed, **kwargs)


def prepare():
    RESULTS.mkdir(parents=True, exist_ok=True)
    protocol_path = RESULTS / "protocol.json"
    source_hashes = hashes()
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text())["source_sha256"] == source_hashes, "Source changed after protocol was frozen"
        return
    protocol = dict(
        environment="Pendulum-v1", algorithm="SAC", training_seeds=SEEDS,
        conditions=MODES, steps_per_from_scratch_run=20000, checkpoints=CHECKPOINTS,
        test_seeds=TEST_SEEDS, learning_curve_seeds=CURVE_SEEDS,
        example_seeds=TEST_SEEDS[:3], common_hyperparameters=BASE_KWARGS,
        main_comparison="Same FP32 master initialization within seed; actor-only weight QAT. Critics, biases, activations, optimizer states are FP32.",
        qat="Symmetric per-output-row INT8 [-127,127] / INT4 [-7,7], detached absmax scales, straight-through gradient.",
        qlora_pilot=dict(parent="fp32-seed42/checkpoint-5000.zip", parent_steps=5000,
                         additional_steps=15000, continuation_seed=404,
                         conditions=["pilot_fp32", "pilot_nf4_lora"], rank=8, alpha=16,
                         targets="All four actor Linear layers; critic remains fully trainable FP32",
                         nf4="16-level NF4, block size 64, FP32 scales, frozen biases and base weights",
                         matching="Same parent policy, critics, entropy coefficient and replay buffer. Fresh actor, critic and entropy optimizers in both arms.",
                         limits="One pilot seed. CPU reference NF4+LoRA; no double quantization, paged optimizer, or native low-bit kernels. Not a full LLM QLoRA benchmark."),
        selection="Final checkpoints only; no early stopping, seed selection, or evaluation-driven hyperparameter tuning",
        primary_statistic="Mean of per-training-seed means on 50 fixed evaluation starts; report all three seeds",
        upright_diagnostic="Fraction of pre-action states within 15 degrees of upright and |angular velocity| <= 1 rad/s; not an environment success flag",
        storage="Packed actor exports only, including biases, scales, metadata and adapters. Excludes critics/optimizer/replay; inference unpacks to FP32.",
        source_sha256=source_hashes,
        versions=dict(python=platform.python_version(), torch=torch.__version__, gymnasium=gym.__version__,
                      stable_baselines3=sb3.__version__, numpy=np.__version__),
        sources=["https://raw.githubusercontent.com/DLR-RM/rl-baselines3-zoo/master/hyperparams/sac.yml",
                 "https://gymnasium.farama.org/environments/classic_control/pendulum/",
                 "https://arxiv.org/abs/2305.14314",
                 "https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/bitsandbytes/functional.py"],
    )
    write_json(protocol_path, protocol)
    for seed in SEEDS:
        env = gym.make("Pendulum-v1")
        model = make_model(env, seed)
        model.save(RESULTS / f"common-initial-seed{seed}.zip")
        env.close()
    print("Protocol frozen; three shared initial checkpoints saved.", flush=True)


def run_one(mode, seed):
    assert json.loads((RESULTS / "protocol.json").read_text())["source_sha256"] == hashes()
    pilot = mode.startswith("pilot_")
    label = mode if pilot else f"{mode}-seed{seed}"
    run_dir = RESULTS / label
    if (run_dir / "result.json").exists():
        print(f"Already completed: {label}", flush=True)
        return
    if run_dir.exists():
        raise FileExistsError(f"Incomplete run preserved: {run_dir}")
    run_dir.mkdir()
    env = Monitor(gym.make("Pendulum-v1"), str(run_dir / "training.monitor.csv"))
    started = time.perf_counter()
    if pilot:
        parent_dir = RESULTS / "fp32-seed42"
        parent = SAC.load(parent_dir / "checkpoint-5000.zip", device="cpu")
        target_mode = "nf4_lora" if mode == "pilot_nf4_lora" else "fp32"
        model = make_model(env, 404, target_mode)
        model.critic.load_state_dict(parent.critic.state_dict())
        model.critic_target.load_state_dict(parent.critic_target.state_dict())
        if target_mode == "nf4_lora":
            replace_actor_layers(model.actor, "nf4_lora", rank=8, alpha=16, fp32_actor=parent.actor)
            model.policy.reset_actor_optimizer(0.001)
        else:
            model.actor.load_state_dict(parent.actor.state_dict())
        with torch.no_grad():
            model.log_ent_coef.copy_(parent.log_ent_coef)
        model.ent_coef_optimizer = torch.optim.Adam([model.log_ent_coef], lr=0.001)
        model.load_replay_buffer(parent_dir / "replay-5000.pkl")
        model.num_timesteps = 5000
        model._n_updates = parent._n_updates
        parent_actor_hash = hash_state(parent.actor)
        inherited_critic_hash = hash_state(model.critic)
        assert inherited_critic_hash == hash_state(parent.critic)
        inherited_replay_pos = model.replay_buffer.pos
        assert inherited_replay_pos == 5000
        del parent
        seed = 404
        first_step = 5000
    else:
        common = SAC.load(RESULTS / f"common-initial-seed{seed}.zip", device="cpu")
        model = make_model(env, seed, mode)
        model.policy.load_state_dict(common.policy.state_dict())
        parent_actor_hash = hash_state(common.actor)
        assert hash_state(model.actor) == parent_actor_hash
        inherited_critic_hash, inherited_replay_pos = None, None
        first_step = 0
        del common
    model.set_random_seed(seed)
    model.set_logger(configure(str(run_dir / "logs"), ["csv"]))
    initial_parameters = {name: p.detach().clone() for name, p in model.actor.named_parameters()}
    initial_buffer_hash = hash_state(model.actor, only_buffers=True)
    initial_updates = model._n_updates
    trainable_actor_parameters = sum(p.numel() for p in model.actor.parameters() if p.requires_grad)
    model.save(run_dir / "initial-policy.zip")
    initial = evaluate(model, TEST_SEEDS, traces=True)
    write_json(run_dir / "before.json", initial)
    curve = [dict(training_steps=first_step, **evaluate(model, CURVE_SEEDS))]
    write_json(run_dir / "learning-curve.json", curve)
    print(f"{label}: start mean={initial['mean_return']:.2f}, actor trainable={trainable_actor_parameters}", flush=True)
    for target in [s for s in CHECKPOINTS if s > first_step]:
        model.learn(total_timesteps=target - model.num_timesteps, reset_num_timesteps=False, log_interval=10)
        assert model.num_timesteps == target
        measured = evaluate(model, CURVE_SEEDS)
        curve.append(dict(training_steps=target, **measured))
        write_json(run_dir / "learning-curve.json", curve)
        if not pilot and mode == "fp32" and seed == 42 and target == 5000:
            model.save(run_dir / "checkpoint-5000.zip")
            model.save_replay_buffer(run_dir / "replay-5000.pkl")
        print(f"{label}: {target}/20000, validation mean={measured['mean_return']:.2f}, elapsed={time.perf_counter()-started:.1f}s", flush=True)
    final = evaluate(model, TEST_SEEDS, traces=True)
    write_json(run_dir / "after.json", final)
    model.save(run_dir / "final-policy.zip")
    export_path = run_dir / "actor-packed.zip"
    export_actor(model.actor, export_path)
    exported = ExportedActor(export_path)
    probes = np.asarray([row["observation"] for example in final["examples"] for row in example["trace"]], dtype=np.float32)
    native_actions, _ = model.predict(probes, deterministic=True)
    export_actions, _ = exported.predict(probes)
    max_export_difference = float(np.max(np.abs(native_actions - export_actions)))
    assert max_export_difference < 2e-5
    changed = {name: int(torch.count_nonzero(p.detach() != initial_parameters[name])) for name, p in model.actor.named_parameters()}
    assert sum(changed.values()) > 0
    if mode == "pilot_nf4_lora":
        assert hash_state(model.actor, only_buffers=True) == initial_buffer_hash
        assert all("lora_" in name for name, _ in model.actor.named_parameters())
    optimizer_steps = sorted({int(state["step"].item()) for state in model.actor.optimizer.state.values() if "step" in state})
    result = dict(label=label, mode=mode, seed=seed, parent_actor_sha256=parent_actor_hash,
                  inherited_critic_sha256=inherited_critic_hash, inherited_replay_position=inherited_replay_pos,
                  start_training_steps=first_step, additional_training_steps=20000-first_step,
                  total_lineage_training_steps=model.num_timesteps, gradient_updates=model._n_updates-initial_updates,
                  actor_optimizer_steps=optimizer_steps, trainable_actor_parameters=trainable_actor_parameters,
                  changed_actor_parameter_elements=changed, initial_actor_buffer_sha256=initial_buffer_hash,
                  final_actor_buffer_sha256=hash_state(model.actor, only_buffers=True),
                  before_mean_return=initial["mean_return"], after_mean_return=final["mean_return"],
                  before_upright_fraction=initial["mean_upright_fraction"], after_upright_fraction=final["mean_upright_fraction"],
                  packed_actor_bytes=export_path.stat().st_size, export_probe_count=len(probes),
                  max_export_action_difference=max_export_difference, wall_seconds=time.perf_counter()-started,
                  source_sha256=hashes())
    write_json(run_dir / "result.json", result)
    print(f"COMPLETED {label}: held-out mean {initial['mean_return']:.2f} -> {final['mean_return']:.2f}", flush=True)
    env.close()


def launch(jobs):
    def child(job):
        mode, seed = job
        subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--mode", mode, "--seed", str(seed)], check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(child, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--mode", choices=MODES + ["pilot_fp32", "pilot_nf4_lora"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.all:
        prepare()
        launch([("fp32",42),("qat8",42),("qat4",42),("qat4",101),("fp32",101),
                ("qat8",101),("qat8",202),("qat4",202),("fp32",202)])
        launch([("pilot_fp32",404),("pilot_nf4_lora",404)])
        print("All nine main runs and two matched pilot arms completed.", flush=True)
    elif args.mode:
        run_one(args.mode, args.seed)
    else:
        parser.error("Use --all or --mode")


if __name__ == "__main__":
    main()
