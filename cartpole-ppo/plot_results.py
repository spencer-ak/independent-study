"""Plot saved observations only; this script does not train a model."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SKILL = Path("/Users/spencer/.codex/skills/scientific-visualization")
sys.path[:0] = [str(SKILL / "scripts"), str(SKILL / "assets")]
from figure_export import export_figure
from style_presets import style_context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    args = parser.parse_args()
    folder = args.result_directory
    curve = json.loads((folder / "learning-curve.json").read_text())
    before = json.loads((folder / "evaluation/before.json").read_text())
    after = json.loads((folder / "evaluation/after.json").read_text())
    steps = [row["training_steps"] for row in curve]
    individual = np.array([[e["return_"] for e in row["episodes"]] for row in curve])
    with style_context("default", palette_name="okabe_ito_on_white"):
        with plt.rc_context({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                             "xtick.labelsize": 9, "ytick.labelsize": 9}):
            fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained", sharey=True)
            for col in range(individual.shape[1]):
                left.plot(steps, individual[:, col], color="#8A8A8A", linewidth=0.8, alpha=0.5)
            left.plot(steps, individual.mean(axis=1), color="#0072B2", marker="o", linewidth=2, label="Mean of 10 starts")
            left.set(title="Learning during one PPO run", xlabel="Training environment steps", ylabel="Episode return (+1 per step)",
                     xticks=[0, 5000, 10000, 15000, 20000, 25000], xlim=(-500, 25500))
            left.tick_params(axis="x", labelrotation=30)
            left.legend(loc="lower right", frameon=False, fontsize=9)
            jitter = np.random.default_rng(0).uniform(-0.04, 0.04, len(before["episodes"]))
            for index, (old, new) in enumerate(zip(before["episodes"], after["episodes"])):
                right.plot([jitter[index], 1 + jitter[index]], [old["return_"], new["return_"]],
                           color="#8A8A8A", marker=".", markersize=4, linewidth=0.7, alpha=0.5)
            right.plot([0, 1], [before["mean_return"], after["mean_return"]], color="#0072B2", marker="D", linewidth=2, label="Mean of 50 starts")
            right.set(title="Same 50 evaluation starts", xticks=[0, 1], xticklabels=["Before RL", "After 25,000 steps"], xlim=(-0.25, 1.25), xlabel="Saved policy checkpoint")
            right.legend(loc="lower right", frameon=False, fontsize=9)
            for ax in [left, right]:
                ax.set_ylim(0, 525)
                ax.set_yticks([0, 100, 200, 300, 400, 500])
                ax.axhline(500, color="#444444", linestyle="--", linewidth=0.8, zorder=0)
                ax.grid(axis="y", color="#DDDDDD", linewidth=0.5)
                ax.spines[["top", "right"]].set_visible(False)
            provenance = dict(audience="Independent study; general web figure, no journal submission specified",
                              source_files={name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in ["learning-curve.json", "evaluation/before.json", "evaluation/after.json"]},
                              replication="One training seed, 42. Left: 10 repeated development starts. Right: 50 paired evaluation starts.",
                              transformations=["Arithmetic mean across episode returns", "No smoothing or exclusions", "Horizontal-only deterministic jitter on right; seed 0"],
                              uncertainty="No confidence interval. Gray lines are individual starting-state results, not separate training runs.",
                              limits="0 to 525 return, including zero; dashed line is the 500-step episode cap",
                              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            export_figure(fig, folder / "learning-results", formats=["png", "svg"], dpi=200,
                          bbox_inches=None, transparent=False, provenance=provenance, write_manifest=True)
            plt.close(fig)
    caption = (
        "CartPole-v1 PPO training, one seed (42), exactly 25,000 training steps. "
        "Left: blue mean return on ten fixed development starts; gray lines show each start, without smoothing. "
        "Right: paired returns for the same 50 evaluation starts before and after training; horizontal jitter separates overlaps. "
        "The dashed line marks the 500-step cap. No confidence interval or training-seed generalization is claimed. "
        f"Observed evaluation mean: {before['mean_return']:.2f} before, {after['mean_return']:.2f} after.\n"
    )
    (folder / "figure-description.txt").write_text(caption)
    print(caption)


if __name__ == "__main__":
    main()
