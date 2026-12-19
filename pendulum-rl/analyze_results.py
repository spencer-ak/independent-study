"""Create seed-level tables, annotated examples, and a provenance-tracked figure."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_experiment import RESULTS, SEEDS, write_json

SKILL_ROOT = Path("/Users/spencer/.codex/skills/scientific-visualization")
sys.path[:0] = [str(SKILL_ROOT / "scripts"), str(SKILL_ROOT / "assets")]
from figure_export import export_figure
from style_presets import style_context

LABELS = {"fp32": "FP32", "qat8": "8-bit QAT", "qat4": "4-bit QAT"}
COLORS = {"fp32": "#0072B2", "qat8": "#D55E00", "qat4": "#009E73"}
MARKERS = {"fp32": "o", "qat8": "s", "qat4": "^"}
STYLES = {"fp32": "-", "qat8": "--", "qat4": "-."}


def read(path):
    return json.loads(Path(path).read_text())


def main():
    verification = read(RESULTS / "verification.json")
    assert verification["status"] == "passed"
    groups = {}
    run_rows, episode_rows = [], []
    for mode in LABELS:
        runs = [read(RESULTS / f"{mode}-seed{seed}" / "result.json") for seed in SEEDS]
        before = np.array([r["before_mean_return"] for r in runs])
        after = np.array([r["after_mean_return"] for r in runs])
        groups[mode] = dict(before_mean=float(before.mean()), after_mean=float(after.mean()),
                            after_between_seed_sd=float(after.std(ddof=1)),
                            before_by_seed=before.tolist(), after_by_seed=after.tolist(),
                            paired_improvement_by_seed=(after-before).tolist(),
                            packed_actor_bytes=runs[0]["packed_actor_bytes"],
                            seed_count=3, evaluation_starts_per_model=50)
        for run in runs:
            run_rows.append({key:run[key] for key in ["label", "seed", "before_mean_return", "after_mean_return",
                             "trainable_actor_parameters", "packed_actor_bytes", "gradient_updates", "wall_seconds"]})
    pilot = {mode: read(RESULTS / mode / "result.json") for mode in ["pilot_fp32", "pilot_nf4_lora"]}
    for run in pilot.values():
        run_rows.append({key:run[key] for key in run_rows[0]})
    for directory in sorted(RESULTS.iterdir()):
        if not directory.is_dir() or not (directory / "result.json").exists():
            continue
        for phase in ["before", "after", "packed-evaluation"]:
            for episode in read(directory / f"{phase}.json")["episodes"]:
                episode_rows.append(dict(condition=directory.name, phase=phase, **episode))
    for name, rows in [("run-results.csv", run_rows), ("episode-results.csv", episode_rows)]:
        with (RESULTS / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    float_after = np.array(groups["fp32"]["after_by_seed"])
    paired_gaps = {mode: (np.array(groups[mode]["after_by_seed"])-float_after).tolist() for mode in ["qat8", "qat4"]}
    summary = dict(rl_ran=True, training_steps=verification["total_new_training_steps"], groups=groups,
                   paired_final_reward_difference_vs_fp32=paired_gaps, pilot=pilot,
                   interpretation="Higher return is better. Main results use three training seeds, not 150 independent training runs. Pilot has one shared parent and one adaptation seed.")
    write_json(RESULTS / "summary.json", summary)
    lines = ["# Observed Pendulum RL results", "", "All main runs trained from the same master initialization within seed for exactly 20,000 SAC steps.", "",
             "| Condition | Before mean | After mean ± SD across 3 training seeds | Seed 42 | Seed 101 | Seed 202 | Packed actor bytes |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, group in groups.items():
        seed_values = " | ".join(f"{v:.2f}" for v in group["after_by_seed"])
        lines.append(f"| {LABELS[mode]} | {group['before_mean']:.2f} | {group['after_mean']:.2f} ± {group['after_between_seed_sd']:.2f} | {seed_values} | {group['packed_actor_bytes']:,} |")
    lines += ["", "Each model was evaluated on the same 50 starts before and after training. Return is summed over 200 steps; less negative is better. The SD describes three training-seed means, not episode spread or a confidence interval.", "",
              "| Separate fine-tuning pilot | Before | After | Trainable actor parameters | Packed actor bytes |", "|---|---:|---:|---:|---:|"]
    for mode, run in pilot.items():
        lines.append(f"| {mode} | {run['before_mean_return']:.2f} | {run['after_mean_return']:.2f} | {run['trainable_actor_parameters']:,} | {run['packed_actor_bytes']:,} |")
    lines += ["", "Pilot arms inherit seed 42's 5,000-step FP32 checkpoint and replay, then perform 15,000 more SAC steps with fresh optimizers and continuation seed 404. NF4 + LoRA uses frozen 4-bit blocks and rank-8 adapters. This CPU reference omits double quantization and paged optimizers; it is not a full LLM QLoRA implementation.", "",
              "Packed files include actor matrices, scales, biases, metadata, and adapters when present. They exclude critics, optimizers and replay. All inference and training matrix multiplication uses FP32; no speed or runtime memory savings were measured."]
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n")
    annotations = ["# Three predeclared annotated outputs", "", "The examples use the first three held-out starts and training seed 42; none were selected for their outcome."]
    for index, seed in enumerate(range(43000,43003)):
        fp_before = read(RESULTS / "fp32-seed42" / "before.json")["examples"][index]
        outputs = {mode:read(RESULTS / f"{mode}-seed42" / "after.json")["examples"][index] for mode in LABELS}
        annotations += ["", f"## Output {index+1}: evaluation seed {seed}", "",
                        f"Initial FP32 return: {fp_before['episode_return']:.2f}. Trained returns: " + "; ".join(f"{LABELS[m]} {e['episode_return']:.2f}" for m,e in outputs.items()) + ".",
                        "All policies receive the same initial physical state. These are individual episodes, not success-rate estimates.", ""]
        for mode, example in outputs.items():
            trace = example["trace"]
            first, late = trace[0], trace[150]
            angle = np.degrees(np.arctan2(late["observation"][1], late["observation"][0]))
            annotations.append(f"- {LABELS[mode]}: first torque {first['action'][0]:.4f}; at step 150, angle {angle:.2f}°, angular velocity {late['observation'][2]:.4f} rad/s, torque {late['action'][0]:.4f}, reward {late['reward']:.6f}.")
    (RESULTS / "annotated-outputs.md").write_text("\n".join(annotations) + "\n")
    with style_context("default", palette_name="okabe_ito_on_white"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", gridspec_kw={"width_ratios":[1.4,1]})
        for mode in LABELS:
            curves = [read(RESULTS / f"{mode}-seed{seed}" / "learning-curve.json") for seed in SEEDS]
            x = np.array([p["training_steps"] for p in curves[0]])
            y = np.array([[p["mean_return"] for p in curve] for curve in curves])
            # Thin lines preserve all independent training runs; no smoothing or CI.
            for values in y:
                axes[0].plot(x, values, color=COLORS[mode], linewidth=0.9, linestyle=STYLES[mode])
            axes[0].plot(x, y.mean(axis=0), color=COLORS[mode], marker=MARKERS[mode],
                         linestyle=STYLES[mode], linewidth=2.3, markersize=6, label=LABELS[mode])
        axes[0].set(title="Learning from untrained weights", xlabel="SAC training steps", ylabel="Mean episode return (higher is better)", ylim=(-1600,0), xticks=[0,5000,10000,15000,20000])
        axes[0].ticklabel_format(axis="x", style="plain")
        axes[0].legend(loc="lower right", frameon=False)
        for seed_index, seed in enumerate(SEEDS):
            values = [groups[mode]["after_by_seed"][seed_index] for mode in LABELS]
            axes[1].plot(np.arange(3) + [-0.06,0,0.06][seed_index], values, color="#555555", linewidth=0.9, zorder=1)
        for index, mode in enumerate(LABELS):
            group = groups[mode]
            axes[1].scatter(index + np.array([-0.06,0,0.06]), group["after_by_seed"], color=COLORS[mode], marker=MARKERS[mode], s=52, zorder=3)
            axes[1].plot([index-0.13,index+0.13], [group["after_mean"]]*2, color="black", linewidth=2.5, zorder=4)
        axes[1].set(title="Final scores: expanded vertical scale", ylabel="Mean return on 50 held-out starts", xticks=range(3), xticklabels=list(LABELS.values()))
        for axis in axes:
            axis.grid(axis="y", color="#dddddd", linewidth=0.6)
            axis.spines[["top","right"]].set_visible(False)
        fig.suptitle("Pendulum: all three precisions learned", fontsize=14)
        fig.supxlabel("Left: thin lines = individual seeds; thick lines = 3-seed means (10 validation starts).\nRight: points = seed means on 50 test starts; black marks = group means. Horizontal offsets separate seeds.", fontsize=8.5)
        export_figure(fig, RESULTS / "learning-results", formats=["png","svg"], dpi=200, bbox_inches=None,
                      transparent=False, write_manifest=True,
                      provenance=dict(raw_data=["*/learning-curve.json", "*/after.json"],
                                      transformations="Unweighted mean of per-training-seed episode means; no smoothing; raw seed outcomes retained; deterministic +/-0.06 category offsets separate final seed points",
                                      uncertainty="No confidence interval. Three independent training seeds per precision; paired evaluation starts.",
                                      missing_data="None; all scheduled runs included", destination="Independent-study report/blog, general web figure; no journal target"))
        plt.close(fig)
    (RESULTS / "figure-description.txt").write_text(
        "Two-panel Pendulum SAC figure. Left shows all nine learning curves and means for FP32, 8-bit QAT and 4-bit QAT. All begin with poor negative rewards and improve sharply by 5,000 steps. Right expands the vertical scale to show all three final seed means per precision, paired across initializations, with black group means. Higher, less negative reward is better. Exact numbers are in RESULTS.md and run-results.csv; curves are in each run's learning-curve.json. No confidence intervals or smoothing are used.\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
