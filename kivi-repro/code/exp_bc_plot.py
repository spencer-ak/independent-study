import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "outputs" / "exp_bc"
FIG_DIR = DATA_DIR / "figures"
STYLE_PATH = Path("/Users/spencer/.codex/skills/scientific-visualization/assets/publication.mplstyle")

OKABE = {
    "k_ch_v_tok": ("#0072B2", "o", "-", "KIVI: K-ch, V-tok"),
    "k_ch_v_ch": ("#009E73", "s", "--", "M2: K-ch, V-ch"),
    "k_tok_v_tok": ("#D55E00", "^", "-.", "M1: K-tok, V-tok"),
    "k_tok_v_ch": ("#CC79A7", "D", ":", "M3: K-tok, V-ch"),
}
BLACK = "#000000"


def apply_style():
    if STYLE_PATH.exists():
        plt.style.use(str(STYLE_PATH))
    mpl.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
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
    png_p = FIG_DIR / f"{stem}.png"
    pdf_p = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_p, dpi=dpi, facecolor="white", edgecolor="white")
    fig.savefig(pdf_p, dpi=dpi, facecolor="white", edgecolor="white")
    plt.close(fig)
    return png_p, pdf_p


def plot_fig_bc1_error_cascade(layer_data: dict):
    bits_list = [2, 4, 8]
    x_pos = np.arange(len(bits_list))
    g_res = layer_data["results"]["g64"]

    panels = [
        ("E_K_mean", "A. Key Matrix Error $E_K$\n$\\|K - \\hat{K}\\|_F / \\|K\\|_F$", ["k_ch_v_tok", "k_tok_v_tok"]),
        ("E_V_mean", "B. Value Matrix Error $E_V$\n$\\|V - \\hat{V}\\|_F / \\|V\\|_F$", ["k_ch_v_tok", "k_ch_v_ch"]),
        ("E_A_mean", "C. Attention Weight Error $E_A$\n$\\|A - \\hat{A}\\|_F / \\|A\\|_F$ (post-softmax)", ["k_ch_v_tok", "k_tok_v_tok"]),
        ("E_H_mean", "D. Attention Output Error $E_H$\n$\\|H - \\hat{H}\\|_F / \\|H\\|_F$", ["k_ch_v_tok", "k_ch_v_ch", "k_tok_v_tok", "k_tok_v_ch"]),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.8), layout="constrained")

    for idx, (metric, title, strats_to_plot) in enumerate(panels):
        ax = axes[idx]
        for sname in strats_to_plot:
            color, marker, ls, label = OKABE[sname]
            if idx == 0:
                label = "K per-channel (KIVI, M2)" if sname == "k_ch_v_tok" else "K per-token (M1, M3)"
            elif idx == 1:
                label = "V per-token (KIVI, M1)" if sname == "k_ch_v_tok" else "V per-channel (M2, M3)"
            elif idx == 2:
                label = "K per-channel (KIVI, M2)" if sname == "k_ch_v_tok" else "K per-token (M1, M3)"

            vals = [g_res[str(b)][sname]["summary"][metric] for b in bits_list]
            ax.plot(
                x_pos, vals, color=color, marker=marker, linestyle=ls,
                linewidth=1.8, markersize=5.5, label=label, zorder=3,
            )
            # Annotate 2-bit and 4-bit endpoints cleanly without collisions
            if idx < 3:
                va = "bottom" if sname in ("k_tok_v_tok", "k_ch_v_tok" if idx == 1 else "") else "top"
                dy = 1.24 if va == "bottom" else 0.76
                for xi in (0, 1):
                    ax.text(
                        x_pos[xi], vals[xi] * dy, f"{vals[xi]:.2f}",
                        ha="center", va=va, fontsize=6.8, color=color, fontweight="bold",
                    )
            else:
                # Panel D: non-overlapping staggered labels at 2-bit
                placements = {
                    "k_tok_v_ch": (0.0, vals[0] * 1.32, "center", "bottom"),
                    "k_tok_v_tok": (-0.10, vals[0] * 1.00, "right", "center"),
                    "k_ch_v_ch": (-0.10, vals[0] * 0.96, "right", "center"),
                    "k_ch_v_tok": (0.0, vals[0] * 0.68, "center", "top"),
                }
                xp, yp, ha, va = placements[sname]
                ax.text(
                    xp, yp, f"{vals[0]:.2f}",
                    ha=ha, va=va, fontsize=6.6, color=color, fontweight="bold",
                )

        ax.set_yscale("log")
        ax.set_ylim(0.0015, 3.2)
        ax.set_xlim(-0.42 if idx == 3 else -0.25, 2.35)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["2-bit\n(4 lvls)", "4-bit\n(16 lvls)", "8-bit\n(256 lvls)"])
        ax.set_title(title, pad=6)
        ax.set_xlabel("Quantization bit width")
        if idx == 0:
            ax.set_ylabel("Mean relative Frobenius error ($\\log_{10}$ scale)")
        else:
            ax.set_yticklabels([])
        ax.grid(True, which="major", axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
        ax.legend(loc="lower left", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.94)

    fig.suptitle(
        "Experiments B & C (Layer-Level Cascade): Matrix vs. Attention Distortion Across 2, 4, and 8 Bits\n"
        "Qwen2.5-0.5B mean over all 24 layers (equal group size G=64, science_prose, T=256). KIVI (K-ch, V-tok) achieves lowest $E_H$ at every bit width.",
        fontsize=9.8,
        fontweight="bold",
    )
    return save_both(fig, "fig_bc1_error_cascade")


def plot_fig_bc2_paradox(layer_data: dict, sink_data: dict):
    s_g64_2 = sink_data["summary"]["g64"]["2"]
    per_l_sink = sink_data["per_layer"]
    layers = np.arange(len(per_l_sink))

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), layout="constrained")

    # Panel A: The Matrix-vs-Attention Error Reversal (Grouped Bar, zero baseline!)
    ax = axes[0]
    categories = ["Matrix error\n$E_V$", "Attention output\n$E_H$ (all tokens)", "Counterfactual $E_H$\n(token 0 unquant.)"]
    v_tok_vals = [s_g64_2["E_V_tok"], s_g64_2["E_H_tok"], s_g64_2["E_H_tok_protect0"]]
    v_ch_vals = [s_g64_2["E_V_ch"], s_g64_2["E_H_ch"], s_g64_2["E_H_ch_protect0"]]

    x = np.arange(len(categories))
    w = 0.34
    b1 = ax.bar(x - w / 2, v_tok_vals, width=w, color="#0072B2", edgecolor=BLACK, linewidth=0.6, label="V per-token (KIVI)")
    b2 = ax.bar(x + w / 2, v_ch_vals, width=w, color="#009E73", edgecolor=BLACK, linewidth=0.6, hatch="///", label="V per-channel (G=64)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax.annotate(
        "Rank reversal:\nlower $E_V$, +50% worse $E_H$",
        xy=(1 + w / 2, v_ch_vals[1] + 0.05),
        xytext=(0.55, 0.80),
        fontsize=6.8,
        color="#333333",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF8EE", edgecolor="#D55E00", lw=0.7),
    )
    ax.set_ylim(0.0, 0.93)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=7.5)
    ax.set_ylabel("Mean relative Frobenius error (2-bit, V-only)")
    ax.set_title("A. Matrix vs. Attention Error Paradox\nMinimizing $E_V$ Does Not Minimize $E_H$")
    ax.grid(True, axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    # Panel B: Mechanism — Token-0 Attention Sink vs Token-0 Error Share in ||A dV||
    ax = axes[1]
    tok0_mass = [100.0 * r["tok0_attn_mass"] for r in per_l_sink]
    share_ch = [100.0 * r["g64"]["2"]["tok0_err_share_ch"] for r in per_l_sink]
    share_tok = [100.0 * r["g64"]["2"]["tok0_err_share_tok"] for r in per_l_sink]

    ax.plot(layers, share_ch, color="#009E73", linestyle="--", marker="s", markersize=3.8, linewidth=1.6, label=f"Tok-0 share of $\\|A\\Delta V\\|$: V-ch (mean {np.mean(share_ch):.1f}%)")
    ax.plot(layers, share_tok, color="#0072B2", linestyle="-", marker="o", markersize=3.8, linewidth=1.6, label=f"Tok-0 share of $\\|A\\Delta V\\|$: V-tok (mean {np.mean(share_tok):.1f}%)")
    ax.plot(layers, tok0_mass, color=BLACK, linestyle=":", marker="^", markersize=3.4, linewidth=1.3, label=f"Tok-0 attention mass (mean {np.mean(tok0_mass):.1f}%)")

    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.set_xlabel("Transformer layer index")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("B. Why V-Channel Fails: Token-0 Sink\n$\\|V_0\\|=0.32\\times$ norm, yet 39% of attention mass")
    ax.grid(True, axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.3, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.94)

    # Panel C: Isolated K-only vs V-only Ablation Across All 24 Layers (2-bit, G=64)
    ax = axes[2]
    g2 = layer_data["results"]["g64"]["2"]
    eh_k_tok = [r["E_H"] for r in g2["k_tok_only"]["per_layer"]]
    eh_k_ch = [r["E_H"] for r in g2["k_ch_only"]["per_layer"]]
    eh_v_ch = [r["E_H"] for r in g2["v_ch_only"]["per_layer"]]
    eh_v_tok = [r["E_H"] for r in g2["v_tok_only"]["per_layer"]]

    ax.plot(layers, eh_k_tok, color="#D55E00", linestyle="-.", marker="^", markersize=3.8, linewidth=1.6, label=f"K-tok only (mean {np.mean(eh_k_tok):.2f})")
    ax.plot(layers, eh_v_ch, color="#009E73", linestyle="--", marker="s", markersize=3.6, linewidth=1.5, label=f"V-ch only (mean {np.mean(eh_v_ch):.2f})")
    ax.plot(layers, eh_k_ch, color="#0072B2", linestyle="-", marker="o", markersize=3.6, linewidth=1.5, label=f"K-ch only (mean {np.mean(eh_k_ch):.2f})")
    ax.plot(layers, eh_v_tok, color="#CC79A7", linestyle=":", marker="D", markersize=3.4, linewidth=1.5, label=f"V-tok only (mean {np.mean(eh_v_tok):.2f})")

    ax.set_ylim(0, 2.85)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax.set_xlabel("Transformer layer index")
    ax.set_ylabel("Layer attention output error $E_H$ (2-bit, G=64)")
    ax.set_title("C. Isolated K-Only vs. V-Only Errors\nK-tok dominates depth; V-ch spikes at L16 (79% sink)")
    ax.grid(True, axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.94)

    fig.suptitle(
        "Mathematical Mechanism Behind KIVI: Operator-Weighted Error ($A\\Delta V$) vs. Softmax Amplification ($QK^\\top$)\n"
        "Qwen2.5-0.5B, 2-bit equal-group (G=64), science_prose (T=256). Both error sources explain why K-channel + V-token is optimal.",
        fontsize=9.8,
        fontweight="bold",
    )
    return save_both(fig, "fig_bc2_matrix_vs_attention_paradox")


def plot_fig_bc3_model_eval(model_data: dict):
    bits_list = [2, 4, 8]
    x_pos = np.arange(len(bits_list))
    causal = model_data["causal_prefill"]["g64"]
    full = model_data["full_seq"]["g64"]
    strats = ["k_ch_v_tok", "k_ch_v_ch", "k_tok_v_tok", "k_tok_v_ch"]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), layout="constrained")

    # Panel A: Strictly Causal Prefill-Cache Perplexity (log scale)
    ax = axes[0]
    ref_ppl = causal["2"]["baseline"]["aggregate"]["ppl"]
    ax.axhline(ref_ppl, color=BLACK, linestyle=":", linewidth=1.2, label=f"FP32 baseline (PPL={ref_ppl:.1f})", zorder=2)
    for sname in strats:
        color, marker, ls, label = OKABE[sname]
        vals = [causal[str(b)][sname]["aggregate"]["ppl"] for b in bits_list]
        ax.plot(x_pos, vals, color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=5.5, label=label, zorder=3)

    # Clean non-overlapping direct labels at 2-bit
    p2_pos = {
        "k_tok_v_ch": (0.06, 1.18, "left", "bottom"),
        "k_tok_v_tok": (0.06, 0.84, "left", "top"),
        "k_ch_v_ch": (0.06, 1.18, "left", "bottom"),
        "k_ch_v_tok": (-0.08, 0.98, "right", "center"),
    }
    for sname in strats:
        color = OKABE[sname][0]
        v2 = causal["2"][sname]["aggregate"]["ppl"]
        xp, mult, ha, va = p2_pos[sname]
        ax.text(xp, v2 * mult, f"{v2:.1f}", ha=ha, va=va, fontsize=6.7, color=color, fontweight="bold")

    ax.set_yscale("log")
    ax.set_ylim(22, 1650)
    ax.set_xlim(-0.38, 2.30)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["2-bit", "4-bit", "8-bit"])
    ax.set_xlabel("KV cache quantization precision")
    ax.set_ylabel("Continuation perplexity ($\\log_{10}$ scale, lower better)")
    ax.set_title("A. Causal Prefill Cache Perplexity\n(192-tok quantized prefix $\\to$ 63-tok continuation × 3)")
    ax.grid(True, which="major", axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.94)

    # Panel B: Next-Token KL Divergence (Causal Prefill, log scale)
    ax = axes[1]
    for sname in strats:
        color, marker, ls, label = OKABE[sname]
        vals = [max(causal[str(b)][sname]["aggregate"]["kl_mean"], 1e-5) for b in bits_list]
        ax.plot(x_pos, vals, color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=5.5, label=label, zorder=3)

    kl2_pos = {
        "k_tok_v_ch": (0.06, 1.30, "left", "bottom"),
        "k_tok_v_tok": (0.08, 0.78, "left", "top"),
        "k_ch_v_ch": (-0.08, 1.05, "right", "center"),
        "k_ch_v_tok": (-0.08, 0.72, "right", "center"),
    }
    for sname in strats:
        color = OKABE[sname][0]
        v2 = causal["2"][sname]["aggregate"]["kl_mean"]
        xp, mult, ha, va = kl2_pos[sname]
        ax.text(xp, v2 * mult, f"{v2:.2f}", ha=ha, va=va, fontsize=6.7, color=color, fontweight="bold")

    ax.set_yscale("log")
    ax.set_ylim(5e-5, 13.0)
    ax.set_xlim(-0.38, 2.30)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["2-bit", "4-bit", "8-bit"])
    ax.set_xlabel("KV cache quantization precision")
    ax.set_ylabel("Mean next-token $\\mathrm{KL}(p_{\\mathrm{FP32}} \\| p_{\\mathrm{quant}})$ (nats)")
    ax.set_title("B. Next-Token Distribution Drift (KL)\nK-token KL is 6–200× worse across all bit widths")
    ax.grid(True, which="major", axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
    ax.legend(loc="lower left", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.94)

    # Panel C: Top-1 Next-Token Agreement (%) at 2-bit and 4-bit (Causal Prefill & Full-Seq Comparison, zero baseline bars)
    ax = axes[2]
    groups = ["Causal 2-bit", "Causal 4-bit", "Full-Seq 2-bit", "Full-Seq 4-bit"]
    x = np.arange(len(groups))
    w = 0.19
    hatches = ["", "///", "...", "xxx"]
    for i, sname in enumerate(strats):
        color, _, _, label = OKABE[sname]
        vals = [
            100.0 * causal["2"][sname]["aggregate"]["top1_agree"],
            100.0 * causal["4"][sname]["aggregate"]["top1_agree"],
            100.0 * full["2"][sname]["aggregate"]["top1_agree"],
            100.0 * full["4"][sname]["aggregate"]["top1_agree"],
        ]
        bars = ax.bar(
            x + (i - 1.5) * w, vals, width=w, color=color,
            edgecolor=BLACK, linewidth=0.5, hatch=hatches[i], label=label,
        )
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}",
                ha="center", va="bottom", fontsize=5.8, fontweight="bold",
            )

    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=7.2)
    ax.set_xlabel("Evaluation regime & bit width")
    ax.set_ylabel("Top-1 next-token agreement vs. FP32 (%)")
    ax.set_title("C. Top-1 Prediction Agreement (%)\nConsistent ranking: KIVI > M2 >> M1 > M3")
    ax.grid(True, axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.0, ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.94)

    fig.suptitle(
        "Experiment C (Model-Level Validation): All-24-Layer KV Quantization in Qwen2.5-0.5B (G=64, 3 Prose Passages)\n"
        "Same bit precision, opposite outcomes: KIVI (K-ch, V-tok) preserves next-token distributions while K-token collapses even at 4-bit",
        fontsize=9.8,
        fontweight="bold",
    )
    return save_both(fig, "fig_bc3_model_level_eval")


def main():
    apply_style()
    layer_data = json.loads((DATA_DIR / "exp_bc_layer_metrics.json").read_text())
    sink_data = json.loads((DATA_DIR / "exp_c_sink_paradox.json").read_text())
    model_data = json.loads((DATA_DIR / "exp_c_model_metrics.json").read_text())

    outputs = {}
    for name, fn in [
        ("fig_bc1_error_cascade", lambda: plot_fig_bc1_error_cascade(layer_data)),
        ("fig_bc2_matrix_vs_attention_paradox", lambda: plot_fig_bc2_paradox(layer_data, sink_data)),
        ("fig_bc3_model_level_eval", lambda: plot_fig_bc3_model_eval(model_data)),
    ]:
        png_p, pdf_p = fn()
        outputs[name] = {"png": str(png_p), "pdf": str(pdf_p)}
        print(f"Wrote {png_p} and {pdf_p}")

    manifest = {
        "experiment": "Experiments B & C — Quantization Strategy Comparison, Mathematical Consequences & Model-Level Eval",
        "model_id": model_data["model_id"],
        "raw_data": {
            "layer_metrics": str(DATA_DIR / "exp_bc_layer_metrics.json"),
            "sink_paradox": str(DATA_DIR / "exp_c_sink_paradox.json"),
            "model_metrics": str(DATA_DIR / "exp_c_model_metrics.json"),
        },
        "transformations": [
            "Equal group size G=64 shown in primary figures (full_axis metrics preserved in JSON)",
            "Log10 y-axes on line/marker error cascade, perplexity, and KL divergence panels spanning 2–4 orders of magnitude",
            "Linear zero-baseline y-axes on all bar charts (Fig BC2 Panel A, Fig BC3 Panel C)",
        ],
        "figures": outputs,
    }
    (FIG_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote provenance manifest -> {FIG_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
