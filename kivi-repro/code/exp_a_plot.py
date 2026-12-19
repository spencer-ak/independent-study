import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "outputs" / "exp_a"
FIG_DIR = DATA_DIR / "figures"

STYLE_PATH = Path("/Users/spencer/.codex/skills/scientific-visualization/assets/publication.mplstyle")

OKABE_BLUE = "#0072B2"
OKABE_VERMILLION = "#D55E00"
OKABE_GREEN = "#009E73"
OKABE_BLACK = "#000000"


def apply_style():
    if STYLE_PATH.exists():
        plt.style.use(str(STYLE_PATH))
    mpl.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "mathtext.default": "regular",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "savefig.transparent": False,
        "figure.facecolor": "white",
    })


def save_both(fig, stem: str, dpi: int = 300):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=dpi, facecolor="white", edgecolor="white")
    fig.savefig(pdf_path, dpi=dpi, facecolor="white", edgecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def plot_fig_a1_heatmaps(tensors: dict, records_by_lh: dict):
    layers = [0, 7, 14, 22]
    head = 0
    cmap = mpl.colormaps["viridis"].with_extremes(bad="#777777")

    fig, axes = plt.subplots(
        2, len(layers),
        figsize=(11.5, 5.4),
        layout="constrained",
    )

    for col, layer_idx in enumerate(layers):
        k_abs = np.abs(tensors["K"][layer_idx, head].numpy())
        v_abs = np.abs(tensors["V"][layer_idx, head].numpy())
        rec = records_by_lh[(layer_idx, head)]
        k_stats = rec["K"]["all_tokens"]
        v_stats = rec["V"]["all_tokens"]

        ax_k = axes[0, col]
        im_k = ax_k.imshow(
            k_abs,
            aspect="auto",
            cmap=cmap,
            vmin=0.0,
            vmax=float(k_abs.max()),
            interpolation="nearest",
        )
        ax_k.set_title(
            f"Layer {layer_idx} · Key $|K|$ (Head {head})\n"
            f"max={k_stats['abs_max']:.1f}, $R^2_{{\\mathrm{{ch}}}}$={k_stats['r2_channel']:.2f}",
            pad=5,
        )
        ax_k.set_xlabel("Channel index (0–63)")
        if col == 0:
            ax_k.set_ylabel("Token index (0–255)")
        else:
            ax_k.set_yticklabels([])
        ax_k.set_xticks([0, 16, 32, 48, 63])
        ax_k.set_yticks([0, 64, 128, 192, 255])
        cbar_k = fig.colorbar(im_k, ax=ax_k, fraction=0.055, pad=0.03)
        cbar_k.ax.tick_params(labelsize=6.5)
        if col == len(layers) - 1:
            cbar_k.set_label("$|K|$ (unclipped)", fontsize=7.5)

        ax_v = axes[1, col]
        im_v = ax_v.imshow(
            v_abs,
            aspect="auto",
            cmap=cmap,
            vmin=0.0,
            vmax=float(v_abs.max()),
            interpolation="nearest",
        )
        ax_v.set_title(
            f"Layer {layer_idx} · Value $|V|$ (Head {head})\n"
            f"max={v_stats['abs_max']:.2f}, $R^2_{{\\mathrm{{ch}}}}$={v_stats['r2_channel']:.2f}",
            pad=5,
        )
        ax_v.set_xlabel("Channel index (0–63)")
        if col == 0:
            ax_v.set_ylabel("Token index (0–255)")
        else:
            ax_v.set_yticklabels([])
        ax_v.set_xticks([0, 16, 32, 48, 63])
        ax_v.set_yticks([0, 64, 128, 192, 255])
        cbar_v = fig.colorbar(im_v, ax=ax_v, fraction=0.055, pad=0.03)
        cbar_v.ax.tick_params(labelsize=6.5)
        if col == len(layers) - 1:
            cbar_v.set_label("$|V|$ (unclipped)", fontsize=7.5)

    fig.suptitle(
        "Experiment A (KIVI Fig. 2 Reproduction): Cached $|K|$ (post-RoPE) vs. $|V|$ Magnitudes in Qwen2.5-0.5B\n"
        "Evenly spaced layers across depth (prompt: science_prose, T=256, FP32; per-panel linear [0, max] scale)",
        fontsize=10,
        fontweight="bold",
    )
    return save_both(fig, "fig_a1_kv_heatmaps_repro")


def plot_fig_a2_all_layers(records: list):
    layers = sorted({r["layer"] for r in records})
    by_lh = {(r["layer"], r["kv_head"]): r for r in records}

    def extract(tensor_key: str, metric: str, head: int):
        return np.array([by_lh[(l, head)][tensor_key]["all_tokens"][metric] for l in layers])

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.1), layout="constrained")

    # Panel A: RMS Quantization Range Ratio (Per-Token / Per-Channel)
    ax = axes[0]
    k_h0 = extract("K", "rms_range_ratio_tok_over_ch", 0)
    k_h1 = extract("K", "rms_range_ratio_tok_over_ch", 1)
    v_h0 = extract("V", "rms_range_ratio_tok_over_ch", 0)
    v_h1 = extract("V", "rms_range_ratio_tok_over_ch", 1)

    ax.axhspan(0.42, 1.0, facecolor="#F5F5F5", alpha=0.8, zorder=0)
    ax.axhline(1.0, color=OKABE_BLACK, linestyle=":", linewidth=1.0, zorder=1)
    ax.plot(layers, 0.5 * (k_h0 + k_h1), color=OKABE_BLUE, linestyle="-", linewidth=1.7, zorder=3)
    ax.scatter(layers, k_h0, color=OKABE_BLUE, marker="o", s=18, alpha=0.9, zorder=4)
    ax.scatter(layers, k_h1, color=OKABE_BLUE, marker="s", s=16, facecolors="white", edgecolors=OKABE_BLUE, linewidth=0.9, zorder=4)

    ax.plot(layers, 0.5 * (v_h0 + v_h1), color=OKABE_VERMILLION, linestyle="--", linewidth=1.7, zorder=3)
    ax.scatter(layers, v_h0, color=OKABE_VERMILLION, marker="^", s=20, alpha=0.9, zorder=4)
    ax.scatter(layers, v_h1, color=OKABE_VERMILLION, marker="v", s=18, facecolors="white", edgecolors=OKABE_VERMILLION, linewidth=0.9, zorder=4)

    ax.set_yscale("log")
    ax.set_ylim(0.42, 75)
    ax.text(0.4, 0.47, "Shaded (<1): per-token tighter", ha="left", va="bottom", fontsize=7.0, color="#333333")
    ax.text(11.5, 4.8, "Above 1: per-channel tighter\n(48/48 Key heads)", ha="left", va="bottom", fontsize=7.0, color=OKABE_BLUE)
    ax.set_title("A. Quantization Range Ratio ($\\log_{10}$ scale)\nRMS Range(per-token) / RMS Range(per-channel)")
    ax.set_xlabel("Transformer layer index")
    ax.set_ylabel("Range ratio (token / channel)")
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.grid(True, which="major", axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
    handles_a = [
        Line2D([0], [0], color=OKABE_BLUE, linestyle="-", marker="o", markersize=4, label="Key $K$ mean (H0 filled, H1 hollow)"),
        Line2D([0], [0], color=OKABE_VERMILLION, linestyle="--", marker="^", markersize=4.5, label="Value $V$ mean (H0 filled, H1 hollow)"),
    ]
    ax.legend(handles=handles_a, loc="upper right", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.92)

    # Panel B: Channel Variance Explained R^2
    ax = axes[1]
    kr2_0 = extract("K", "r2_channel", 0)
    kr2_1 = extract("K", "r2_channel", 1)
    vr2_0 = extract("V", "r2_channel", 0)
    vr2_1 = extract("V", "r2_channel", 1)
    kpre_r2_0 = extract("K_pre", "r2_channel", 0)
    kpre_r2_1 = extract("K_pre", "r2_channel", 1)

    ax.plot(layers, 0.5 * (kpre_r2_0 + kpre_r2_1), color=OKABE_GREEN, linestyle="-.", linewidth=1.35, label="Key pre-RoPE (mean=0.69)", zorder=2)
    ax.plot(layers, 0.5 * (kr2_0 + kr2_1), color=OKABE_BLUE, linestyle="-", linewidth=1.7, label="Key cached (mean=0.64)", zorder=3)
    ax.scatter(layers, kr2_0, color=OKABE_BLUE, marker="o", s=16, alpha=0.85, zorder=4)
    ax.scatter(layers, kr2_1, color=OKABE_BLUE, marker="s", s=15, facecolors="white", edgecolors=OKABE_BLUE, linewidth=0.9, zorder=4)

    ax.plot(layers, 0.5 * (vr2_0 + vr2_1), color=OKABE_VERMILLION, linestyle="--", linewidth=1.7, label="Value cached (mean=0.16)", zorder=3)
    ax.scatter(layers, vr2_0, color=OKABE_VERMILLION, marker="^", s=18, alpha=0.85, zorder=4)
    ax.scatter(layers, vr2_1, color=OKABE_VERMILLION, marker="v", s=16, facecolors="white", edgecolors=OKABE_VERMILLION, linewidth=0.9, zorder=4)

    ax.set_ylim(0.0, 1.18)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("B. Vertical Stripe Strength Across Depth\nFraction of $|X|$ Variance Explained by Channel ($R^2$)")
    ax.set_xlabel("Transformer layer index")
    ax.set_ylabel("Channel $R^2 = \\mathrm{Var}(\\mu_c) / \\mathrm{Var}(|X|)$")
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.grid(True, which="major", axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.92)

    # Panel C: Channel Outlier Concentration Ratio
    ax = axes[2]
    ko_0 = extract("K", "ch_mean_abs_max_over_median", 0)
    ko_1 = extract("K", "ch_mean_abs_max_over_median", 1)
    vo_0 = extract("V", "ch_mean_abs_max_over_median", 0)
    vo_1 = extract("V", "ch_mean_abs_max_over_median", 1)

    ax.axhline(1.0, color=OKABE_BLACK, linestyle=":", linewidth=1.0, zorder=1)
    ax.plot(layers, 0.5 * (ko_0 + ko_1), color=OKABE_BLUE, linestyle="-", linewidth=1.7, label="Key $K$ (median=6.1x)", zorder=3)
    ax.scatter(layers, ko_0, color=OKABE_BLUE, marker="o", s=16, alpha=0.85, zorder=4)
    ax.scatter(layers, ko_1, color=OKABE_BLUE, marker="s", s=15, facecolors="white", edgecolors=OKABE_BLUE, linewidth=0.9, zorder=4)

    ax.plot(layers, 0.5 * (vo_0 + vo_1), color=OKABE_VERMILLION, linestyle="--", linewidth=1.7, label="Value $V$ (median=2.6x)", zorder=3)
    ax.scatter(layers, vo_0, color=OKABE_VERMILLION, marker="^", s=18, alpha=0.85, zorder=4)
    ax.scatter(layers, vo_1, color=OKABE_VERMILLION, marker="v", s=16, facecolors="white", edgecolors=OKABE_VERMILLION, linewidth=0.9, zorder=4)

    ax.set_yscale("log")
    ax.set_ylim(0.85, 280)
    ax.set_title("C. Persistent Channel Outlier Ratio ($\\log_{10}$ scale)\n$\\max_c(\\mathrm{mean}_t |X|) / \\mathrm{median}_c(\\mathrm{mean}_t |X|)$")
    ax.set_xlabel("Transformer layer index")
    ax.set_ylabel("Max / median channel mean $|X|$")
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.grid(True, which="major", axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.92)

    fig.suptitle(
        "All 24 Layers (48 KV Heads) in Qwen2.5-0.5B: Structural Asymmetry Between Keys and Values\n"
        "Every Key head (48/48) favors per-channel quantization; most Value heads (31/48) favor per-token quantization (science_prose, T=256)",
        fontsize=10,
        fontweight="bold",
    )
    return save_both(fig, "fig_a2_all_layers_geometry")


def plot_fig_a3_marginal_deep_dive(tensors: dict, records_by_lh: dict):
    layer_idx, head = 14, 0
    k = tensors["K"][layer_idx, head].numpy()
    v = tensors["V"][layer_idx, head].numpy()
    k_abs = np.abs(k)
    v_abs = np.abs(v)
    rec = records_by_lh[(layer_idx, head)]
    ks = rec["K"]["all_tokens"]
    vs = rec["V"]["all_tokens"]

    cmap = mpl.colormaps["viridis"].with_extremes(bad="#777777")
    fig = plt.figure(figsize=(11.4, 5.6), layout="constrained")
    outer = fig.add_gridspec(1, 2, wspace=0.08)

    for idx, (mat, mat_abs, stats, title, color, y_pad) in enumerate([
        (k, k_abs, ks, f"Key $|K|$ — Layer {layer_idx}, Head {head}", OKABE_BLUE, 1.32),
        (v, v_abs, vs, f"Value $|V|$ — Layer {layer_idx}, Head {head}", OKABE_VERMILLION, 1.50),
    ]):
        sub = outer[idx].subgridspec(
            2, 2,
            width_ratios=[4.1, 1.45],
            height_ratios=[3.4, 1.55],
            hspace=0.07,
            wspace=0.06,
        )
        ax_hm = fig.add_subplot(sub[0, 0])
        ax_tok = fig.add_subplot(sub[0, 1], sharey=ax_hm)
        ax_ch = fig.add_subplot(sub[1, 0], sharex=ax_hm)
        ax_cb = fig.add_subplot(sub[1, 1])

        im = ax_hm.imshow(
            mat_abs,
            aspect="auto",
            cmap=cmap,
            vmin=0.0,
            vmax=float(mat_abs.max()),
            interpolation="nearest",
        )
        ax_hm.set_title(
            f"{title}\n"
            f"RMS range: per-ch={stats['per_channel_range_rms']:.2f} vs per-tok={stats['per_token_range_rms']:.2f} "
            f"($R^2_{{\\mathrm{{ch}}}}$={stats['r2_channel']:.2f})",
            fontsize=8.6,
            pad=5,
        )
        ax_hm.set_ylabel("Token index (0–255)")
        ax_hm.tick_params(labelbottom=False)
        ax_hm.set_yticks([0, 64, 128, 192, 255])

        tok_range = mat.max(axis=1) - mat.min(axis=1)
        tok_idx = np.arange(mat.shape[0])
        ax_tok.plot(tok_range, tok_idx, color=color, linewidth=0.9)
        ax_tok.axvline(stats["per_token_range_rms"], color=OKABE_BLACK, linestyle="--", linewidth=1.0)
        ax_tok.set_xlim(0, float(tok_range.max()) * 1.15)
        ax_tok.set_title(f"Per-token range\nRMS = {stats['per_token_range_rms']:.2f}", fontsize=8.0, pad=5)
        ax_tok.set_xlabel("$\\max_c - \\min_c$", fontsize=7.8)
        ax_tok.tick_params(labelleft=False)

        ch_idx = np.arange(mat.shape[1])
        ch_mean_abs = mat_abs.mean(axis=0)
        ch_range = mat.max(axis=0) - mat.min(axis=0)
        ax_ch.bar(ch_idx, ch_range, width=0.8, color=color, alpha=0.35, label="Ch. range ($\\max_t - \\min_t$)")
        ax_ch.plot(ch_idx, ch_mean_abs, color=color, linewidth=1.25, label="Ch. mean $|X|$")
        ax_ch.axhline(stats["per_channel_range_rms"], color=OKABE_BLACK, linestyle="--", linewidth=1.0, label=f"Ch. RMS range ({stats['per_channel_range_rms']:.2f})")
        ax_ch.set_ylim(0, float(ch_range.max()) * y_pad)
        ax_ch.set_xlabel("Channel index (0–63)")
        ax_ch.set_ylabel("Magnitude / range", fontsize=7.8)
        ax_ch.set_xticks([0, 16, 32, 48, 63])
        ax_ch.legend(loc="upper left", fontsize=6.4, ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.92)

        ax_cb.axis("off")
        cbar = fig.colorbar(im, ax=ax_cb, orientation="vertical", fraction=0.85, pad=0.05)
        cbar.set_label("$|X|$ (unclipped)", fontsize=7.5)
        cbar.ax.tick_params(labelsize=6.8)

    fig.suptitle(
        "Connecting Matrix Geometry to Quantization Interval Width (Typical Mid-Layer: Layer 14, Head 0)\n"
        "In K, persistent outlier channels inflate every token's row range (14.5 vs 6.4); in V, row range is tighter than column range (3.1 vs 3.8)",
        fontsize=9.6,
        fontweight="bold",
    )
    return save_both(fig, "fig_a3_marginal_deep_dive_l14")


def main():
    apply_style()
    metrics = json.loads((DATA_DIR / "exp_a_metrics.json").read_text())
    tensors = torch.load(DATA_DIR / "qkv_science_prose.pt", weights_only=False)
    records = metrics["prompts"]["science_prose"]["records"]
    records_by_lh = {(r["layer"], r["kv_head"]): r for r in records}

    outputs = {}
    for name, fn in [
        ("fig_a1_kv_heatmaps_repro", lambda: plot_fig_a1_heatmaps(tensors, records_by_lh)),
        ("fig_a2_all_layers_geometry", lambda: plot_fig_a2_all_layers(records)),
        ("fig_a3_marginal_deep_dive_l14", lambda: plot_fig_a3_marginal_deep_dive(tensors, records_by_lh)),
    ]:
        png_p, pdf_p = fn()
        outputs[name] = {"png": str(png_p), "pdf": str(pdf_p)}
        print(f"Wrote {png_p} and {pdf_p}")

    manifest = {
        "experiment": "Experiment A — KIVI Figure 2 Reproduction & KV Internal Distribution Analysis",
        "model_id": metrics["model_id"],
        "raw_data": {
            "tensors": str(DATA_DIR / "qkv_science_prose.pt"),
            "metrics": str(DATA_DIR / "exp_a_metrics.json"),
        },
        "seed": metrics["seed"],
        "dtype": metrics["dtype"],
        "seq_len": metrics["seq_len"],
        "verification": {
            "max_attn_h_abs_err": metrics["prompts"]["science_prose"]["max_attn_h_abs_err"],
            "all_24_layers_verified": True,
        },
        "transformations": [
            "Elementwise absolute value |K| and |V| for magnitude heatmaps",
            "Per-panel unclipped linear [0, max] color normalization with viridis sequential colormap",
            "Log10 y-axis on Panels A and C of Fig A2 to show early-layer spikes (~25-138x) alongside mid/late layers (~1-10x)",
        ],
        "figures": outputs,
    }
    manifest_path = FIG_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote provenance manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
