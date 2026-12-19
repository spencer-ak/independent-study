"""Summarize completed quantization experiments; no model training."""

import argparse
import csv
import json
import struct
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cartpole_quant import PackedActor

SKILL = Path("/Users/spencer/.codex/skills/scientific-visualization")
sys.path[:0] = [str(SKILL / "scripts"), str(SKILL / "assets")]
from figure_export import export_figure
from style_presets import style_context


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    parser.add_argument("--overwrite-figure", action="store_true")
    args = parser.parse_args()
    root = args.result_directory
    rows = read(root / "summary.json")["results"]
    baselines = [next(r for r in rows if r["label"] == f"post-training-{bits}bit") for bits in [32, 8, 4]]
    adapted = {bits: [next(r for r in rows if r["label"] == f"continue-{bits}bit-seed-{seed}") for seed in [101, 202, 303]] for bits in [32, 8, 4]}
    with (root / "condition-results.csv").open("w", newline="") as handle:
        fields = ["condition", "bits", "adaptation_seed", "extra_rl_steps", "packed_actor_bytes", "original_mean", "original_survived_of_50", "fresh_mean", "fresh_survived_of_200", "parent_probe_action_disagreements_of_1500"]
        writer = csv.writer(handle)
        writer.writerow(fields)
        for row in rows:
            writer.writerow([row["label"], row["bit_width"], row["adaptation_seed"], row["extra_training_steps"], row["storage"]["file_bytes"], row["original_50"]["mean_return"], row["original_50"]["survived_500_steps"], row["fresh_200"]["mean_return"], row["fresh_200"]["survived_500_steps"], row["action_disagreements_with_parent"]])
    table = ["| Precision | Packed actor bytes | Original successes | Fresh successes | Fresh mean return |", "| --- | ---: | ---: | ---: | ---: |"]
    for row in baselines:
        table.append(f"| {row['bit_width']}-bit | {row['storage']['file_bytes']:,} | {row['original_50']['survived_500_steps']}/50 | {row['fresh_200']['survived_500_steps']}/200 | {row['fresh_200']['mean_return']:.2f} |")
    table += ["", "Each PPO continuation below used 25,000 additional steps, a fresh optimizer and the same learning rate. Cells are mean return on the 200 fresh starts.", "", "| Precision during continuation | Seed 101 | Seed 202 | Seed 303 | Mean across seeds |", "| --- | ---: | ---: | ---: | ---: |"]
    for bits, cases in adapted.items():
        values = [r["fresh_200"]["mean_return"] for r in cases]
        table.append(f"| {bits}-bit | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} | {np.mean(values):.2f} |")
    (root / "results-table.md").write_text("\n".join(table) + "\n")
    facts = dict(actor_size_reduction_8bit_percent=100 * (1 - baselines[1]["storage"]["file_bytes"] / baselines[0]["storage"]["file_bytes"]),
                 actor_size_reduction_4bit_percent=100 * (1 - baselines[2]["storage"]["file_bytes"] / baselines[0]["storage"]["file_bytes"]),
                 continuation={bits: dict(mean_fresh_return=float(np.mean([r["fresh_200"]["mean_return"] for r in cases])),
                                          min_seed_mean=min(r["fresh_200"]["mean_return"] for r in cases),
                                          max_seed_mean=max(r["fresh_200"]["mean_return"] for r in cases)) for bits, cases in adapted.items()})
    full = PackedActor(root / "post-training-32bit/actor-32bit.bin")
    low = PackedActor(root / "post-training-4bit/actor-4bit.bin")
    raw = (root / "post-training-4bit/actor-4bit.bin").read_bytes()
    length = struct.unpack("<I", raw[8:12])[0]
    body = raw[12 + length:]
    part = low.header["layers"][0]["scales"]
    scales = np.frombuffer(body[part["offset"]:part["offset"] + part["bytes"]], dtype="<f4")
    facts["weight_example"] = dict(layer="first actor linear layer", row=0, column=0,
                                   fp32=float(full.layers[0][0][0, 0]), row_scale=float(scales[0]),
                                   signed_integer_code=int(round(float(low.layers[0][0][0, 0]) / float(scales[0]))),
                                   reconstructed_4bit=float(low.layers[0][0][0, 0]))
    examples = []
    before = read(root / "post-training-32bit/examples/original-50-seed-10000.json")
    after = read(root / "post-training-4bit/examples/original-50-seed-10000.json")
    examples.append(dict(selection="First prespecified original example seed", seed=10000,
                         observations=before["initial_observation"], fp32_return=before["return_"], four_bit_return=after["return_"],
                         annotation="Both policies balance for the full 500-step test, even though their weight precision differs.",
                         sources=["post-training-32bit/examples/original-50-seed-10000.json", "post-training-4bit/examples/original-50-seed-10000.json"]))
    fresh_full = read(root / "post-training-32bit/evaluation/fresh-200.json")["episodes"]
    fresh_low = read(root / "post-training-4bit/evaluation/fresh-200.json")["episodes"]
    first_failure = next(e for e in fresh_low if not e["survived_time_limit"])
    reference = next(e for e in fresh_full if e["seed"] == first_failure["seed"])
    examples.append(dict(selection="First failing 4-bit fresh seed in ascending seed order", seed=first_failure["seed"],
                         fp32_return=reference["return_"], four_bit_return=first_failure["return_"],
                         fp32_final_state=reference["final_observation"], four_bit_final_state=first_failure["final_observation"],
                         annotation="Both versions fail at this start; FP32 also drifts beyond the permitted cart position. Four-bit quantization makes this particular failure occur earlier.",
                         sources=["post-training-32bit/evaluation/fresh-200.json", "post-training-4bit/evaluation/fresh-200.json"]))
    continuation = read(root / "continue-4bit-seed-101/examples/original-50-seed-10000.json")
    examples.append(dict(selection="First adaptation seed and first prespecified example start", adaptation_seed=101, seed=10000,
                         four_bit_before_extra_rl=after["return_"], four_bit_after_extra_rl=continuation["return_"],
                         fresh_mean_before_extra_rl=baselines[2]["fresh_200"]["mean_return"],
                         fresh_mean_after_extra_rl=adapted[4][0]["fresh_200"]["mean_return"],
                         annotation="This particular start still succeeds after extra PPO, but the run's fresh-start mean falls. A successful example alone would hide the average regression. All adaptation seeds are reported in the aggregate table.",
                         sources=["post-training-4bit/examples/original-50-seed-10000.json", "continue-4bit-seed-101/examples/original-50-seed-10000.json", "continue-4bit-seed-101/evaluation/fresh-200.json"]))
    facts["annotated_examples"] = examples
    (root / "analysis.json").write_text(json.dumps(facts, indent=2) + "\n")
    text = ["# Three annotated controller outputs", "These are selected illustrative episode outputs; all 3,000 evaluated episodes are retained. The selection rule is recorded with each example."]
    fence = "`" * 3
    for index, example in enumerate(examples, 1):
        text += [f"## Example {index}", example["selection"], fence + "json\n" + json.dumps({k: v for k, v in example.items() if k not in {"selection", "annotation", "sources"}}, indent=2) + "\n" + fence, example["annotation"]]
        text += [f"[Source {number}]({path})" for number, path in enumerate(example["sources"], 1)]
    (root / "annotated-outputs.md").write_text("\n\n".join(text) + "\n")

    with style_context("default", palette_name="okabe_ito_on_white"):
        with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9}):
            fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
            names = ["FP32", "8-bit", "4-bit"]
            sizes = [r["storage"]["file_bytes"] / 1000 for r in baselines]
            axes[0].bar(names, sizes, color="#0072B2", width=0.55)
            for index, size in enumerate(sizes):
                axes[0].text(index, size + 0.4, f"{size:.2f}", ha="center")
            axes[0].set(title="Actual packed actor storage", ylabel="File size (decimal KB)", ylim=(0, 21.5))
            jitter = np.random.default_rng(0).uniform(-0.05, 0.05, 200)
            for index, row in enumerate(baselines):
                values = [e["return_"] for e in read(root / row["label"] / "evaluation/fresh-200.json")["episodes"]]
                axes[1].scatter(index + jitter, values, color="#555555", s=8, alpha=0.8)
                axes[1].plot(index, np.mean(values), marker="D", color="#0072B2", markersize=5)
                axes[1].text(index, 512, f"{np.mean(values):.2f}", fontsize=8, ha="center")
            axes[1].set(title="Quantization without extra RL", ylabel="Episode return", xticks=range(3), xticklabels=names, xlim=(-0.4, 2.4))
            for index, (seed, color, marker) in enumerate([(101, "#0072B2", "o"), (202, "#D55E00", "s"), (303, "#000000", "^")]):
                values = [adapted[bits][index]["fresh_200"]["mean_return"] for bits in [32, 8, 4]]
                axes[2].plot(names, values, color=color, marker=marker, linewidth=1.5, label=f"Seed {seed}")
            axes[2].set(title="After 25,000 extra PPO steps", ylabel="Mean return on 200 starts")
            axes[2].legend(loc="lower left", fontsize=8, frameon=False)
            for ax in axes[1:]:
                ax.set_ylim(0, 530)
                ax.set_yticks([0, 100, 200, 300, 400, 500])
                ax.axhline(500, color="#555555", linestyle="--", linewidth=0.7)
            for ax in axes:
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(axis="y", color="#DDDDDD", linewidth=0.4)
                ax.set_axisbelow(True)
            provenance = dict(source="summary.json; per-condition evaluation/fresh-200.json", audience="Independent study, general web figure; no journal target",
                              replication="One parent checkpoint; 200 paired fresh starts; three adaptation seeds sharing the parent",
                              transformations=["Decimal bytes / 1000", "Arithmetic means across 200 episodes", "No smoothing, exclusions or confidence intervals", "Horizontal-only jitter, seed 0"],
                              storage="Actor-only files with scales, biases and metadata; FP32 unpacked computation",
                              interpretation="Episode variation is not independent training replication; right panel shows all three adaptation seeds")
            export_figure(fig, root / "quantization-results", formats=["png", "svg"], dpi=200, bbox_inches=None,
                          transparent=False, provenance=provenance, write_manifest=True, overwrite=args.overwrite_figure)
            plt.close(fig)
    caption = "Left: actual actor-only storage, including row scales, biases and metadata. Middle: returns at 200 fixed fresh starts before additional RL; gray dots are episodes and blue diamonds are means. Right: all three adaptation-seed means after matched 25,000-step PPO continuations; FP32 is the training-longer control. All runs share one parent checkpoint. Dashed lines mark the 500-step cap; no confidence intervals or speed gains are claimed."
    (root / "figure-description.txt").write_text(caption + "\n")
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
