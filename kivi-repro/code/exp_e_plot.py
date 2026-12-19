import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
QWEN_A = BASE_DIR / "outputs" / "exp_a" / "exp_a_metrics.json"
QWEN_BC_LAYER = BASE_DIR / "outputs" / "exp_bc" / "exp_bc_layer_metrics.json"
QWEN_BC_MODEL = BASE_DIR / "outputs" / "exp_bc" / "exp_c_model_metrics.json"
LLAMA_ALL = BASE_DIR / "outputs" / "exp_e_tinyllama" / "tinyllama_cross_arch_metrics.json"
LLAMA_TENSORS = BASE_DIR / "outputs" / "exp_e_tinyllama" / "qkv_science_prose.pt"
FIG_DIR = BASE_DIR / "outputs" / "exp_e_tinyllama" / "figures"

STYLE_PATH = Path("/Users/spencer/.codex/skills/scientific-visualization/assets/publication.mplstyle")

OKABE = {
    "k_ch_v_tok": ("#0072B2", "", "KIVI: K-ch, V-tok"),
    "k_tok_v_tok": ("#D55E00", "...", "M1: K-tok, V-tok"),
    "k_ch_v_ch": ("#009E73", "///", "M2: K-ch, V-ch"),
    "k_tok_v_ch": ("#CC79A7", "xxx", "M3: K-tok, V-ch"),
}
BLACK = "#000000"


def apply_style():
    if STYLE_PATH.exists():
        plt.style.use(str(STYLE_PATH))
    mpl.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 8.9,
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 6.8,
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


def plot_cross_arch_comparison(qwen_layer, qwen_model, llama_all):
    strats = ["k_ch_v_tok", "k_tok_v_tok", "k_ch_v_ch", "k_tok_v_ch"]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3), layout="constrained")

    # Panel A: 2-bit Layer-Level Attention Output Error E_H (G=64) across Both Architectures
    ax = axes[0]
    models = ["Qwen2.5-0.5B\n(QKV bias, no BOS)", "TinyLlama-1.1B\n(no bias, Llama-2 arch)"]
    x = np.arange(len(models))
    w = 0.19
    for i, sname in enumerate(strats):
        color, hatch, label = OKABE[sname]
        vals = [
            qwen_layer["results"]["g64"]["2"][sname]["summary"]["E_H_mean"],
            llama_all["exp_bc_layer"]["g64"]["2"][sname]["summary"]["E_H_mean"],
        ]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=color, edgecolor=BLACK, linewidth=0.55, hatch=hatch, label=label)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.set_ylim(0, 2.35)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Mean attention output error $E_H$ (2-bit, G=64)")
    ax.set_title("A. 2-bit Attention Output Error $E_H$\nKIVI wins on both; TinyLlama matches KIVI order")
    ax.grid(True, axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
    ax.legend(loc="upper left", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.94)

    # Panel B: Universal Matrix-vs-Attention Error Paradox (V-only, 2-bit, G=64)
    ax = axes[1]
    groups = ["Qwen2.5\n$E_V$", "Qwen2.5\n$E_H$", "TinyLlama\n$E_V$", "TinyLlama\n$E_H$"]
    x2 = np.arange(len(groups))
    w2 = 0.34
    q_vt = qwen_layer["results"]["g64"]["2"]["v_tok_only"]["summary"]
    q_vc = qwen_layer["results"]["g64"]["2"]["v_ch_only"]["summary"]
    l_vt = llama_all["exp_bc_layer"]["g64"]["2"]["v_tok_only"]["summary"]
    l_vc = llama_all["exp_bc_layer"]["g64"]["2"]["v_ch_only"]["summary"]
    v_tok_bars = [q_vt["E_V_mean"], q_vt["E_H_mean"], l_vt["E_V_mean"], l_vt["E_H_mean"]]
    v_ch_bars = [q_vc["E_V_mean"], q_vc["E_H_mean"], l_vc["E_V_mean"], l_vc["E_H_mean"]]

    b1 = ax.bar(x2 - w2 / 2, v_tok_bars, width=w2, color="#0072B2", edgecolor=BLACK, linewidth=0.55, label="V per-token (KIVI)")
    b2 = ax.bar(x2 + w2 / 2, v_ch_bars, width=w2, color="#009E73", edgecolor=BLACK, linewidth=0.55, hatch="///", label="V per-channel (G=64)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.axvline(1.5, color="#888888", linestyle=":", linewidth=0.9)
    ax.annotate(
        "Lower $E_V$ (0.43),\n3.6× worse $E_H$ (1.47)!",
        xy=(3 + w2 / 2, 1.56),
        xytext=(2.35, 1.72),
        fontsize=6.6,
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF8EE", edgecolor="#D55E00", lw=0.7),
    )
    ax.set_ylim(0, 1.98)
    ax.set_xticks(x2)
    ax.set_xticklabels(groups, fontsize=7.4)
    ax.set_ylabel("Mean relative Frobenius error (2-bit, V-only)")
    ax.set_title("B. Universal $E_V$ vs. $E_H$ Paradox\nNear-zero Value sinks amplify $A\\Delta V$ in both models")
    ax.grid(True, axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
    ax.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.94)

    # Panel C: Model-Level 2-bit Top-1 Agreement (%) vs KIVI Table 1 Reference (Llama-2-13B CoQA)
    ax = axes[2]
    cats = ["Qwen2.5-0.5B\nCausal 2-bit\n(Top-1 %)", "TinyLlama-1.1B\nCausal 2-bit\n(Top-1 %)", "KIVI Table 1\nLlama-2-13B\n(CoQA Score)"]
    x3 = np.arange(len(cats))
    w3 = 0.19
    kivi_pub = {"k_ch_v_tok": 63.53, "k_tok_v_tok": 52.93, "k_ch_v_ch": 2.88, "k_tok_v_ch": 2.80}
    for i, sname in enumerate(strats):
        color, hatch, label = OKABE[sname]
        vals = [
            100.0 * qwen_model["causal_prefill"]["g64"]["2"][sname]["aggregate"]["top1_agree"],
            100.0 * llama_all["exp_c_causal_prefill"]["g64"]["2"][sname]["aggregate"]["top1_agree"],
            kivi_pub[sname],
        ]
        bars = ax.bar(x3 + (i - 1.5) * w3, vals, width=w3, color=color, edgecolor=BLACK, linewidth=0.55, hatch=hatch, label=label)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}" if h < 10 else f"{h:.0f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax.axvline(1.5, color="#888888", linestyle=":", linewidth=0.9)
    ax.set_ylim(0, 96)
    ax.set_xticks(x3)
    ax.set_xticklabels(cats, fontsize=7.1)
    ax.set_ylabel("Top-1 agreement (%)  |  Published CoQA score")
    ax.set_title("C. Model-Level 2-bit Ranking vs. KIVI Table 1\nTinyLlama reproduces exact #1 > #2 >> #3 > #4 pattern")
    ax.grid(True, axis="y", linestyle="-", linewidth=0.35, alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.1, ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.94)

    fig.suptitle(
        "Cross-Architecture Verification: Qwen2.5-0.5B vs. TinyLlama-1.1B (Llama-2 Arch) vs. KIVI Table 1\n"
        "Removing Qwen's QKV bias recovers KIVI Table 1's exact ranking; KIVI (K-ch, V-tok) is #1 across every architecture and metric",
        fontsize=9.8,
        fontweight="bold",
    )
    return save_both(fig, "fig_e1_cross_arch_comparison")


def plot_tinyllama_heatmaps(tensors: dict, llama_all: dict):
    layers = [0, 7, 14, 21]
    head = 0
    recs = {(r["layer"], r["kv_head"]): r for r in llama_all["exp_a"]["science_prose"]["records"]}
    cmap = mpl.colormaps["viridis"].with_extremes(bad="#777777")

    fig, axes = plt.subplots(2, len(layers), figsize=(11.5, 5.4), layout="constrained")
    for col, l in enumerate(layers):
        k_abs = np.abs(tensors["K"][l, head].numpy())
        v_abs = np.abs(tensors["V"][l, head].numpy())
        ks = recs[(l, head)]["K"]["all_tokens"]
        vs = recs[(l, head)]["V"]["all_tokens"]

        ax_k = axes[0, col]
        im_k = ax_k.imshow(k_abs, aspect="auto", cmap=cmap, vmin=0.0, vmax=float(k_abs.max()), interpolation="nearest")
        ax_k.set_title(f"Layer {l} · Key $|K|$ (Head {head})\nmax={ks['abs_max']:.1f}, $R^2_{{\\mathrm{{ch}}}}$={ks['r2_channel']:.2f}", pad=5)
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
        im_v = ax_v.imshow(v_abs, aspect="auto", cmap=cmap, vmin=0.0, vmax=float(v_abs.max()), interpolation="nearest")
        ax_v.set_title(f"Layer {l} · Value $|V|$ (Head {head})\nmax={vs['abs_max']:.2f}, $R^2_{{\\mathrm{{ch}}}}$={vs['r2_channel']:.2f}", pad=5)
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
        "Cross-Architecture Fig. 2 Reproduction: Cached $|K|$ vs. $|V|$ in TinyLlama-1.1B (No QKV Bias, RoPE $\\theta=10^4$)\n"
        "Persistent vertical channel outliers in $|K|$ (mean $R^2_{\\mathrm{ch}}=0.67$) vs. isotropic $|V|$ (mean $R^2_{\\mathrm{ch}}=0.11$) hold without QKV bias",
        fontsize=9.8,
        fontweight="bold",
    )
    return save_both(fig, "fig_e2_tinyllama_heatmaps")


def main():
    apply_style()
    qwen_layer = json.loads(QWEN_BC_LAYER.read_text())
    qwen_model = json.loads(QWEN_BC_MODEL.read_text())
    llama_all = json.loads(LLAMA_ALL.read_text())
    tensors = torch.load(LLAMA_TENSORS, weights_only=False)

    p1, pdf1 = plot_cross_arch_comparison(qwen_layer, qwen_model, llama_all)
    p2, pdf2 = plot_tinyllama_heatmaps(tensors, llama_all)
    print(f"Wrote {p1} and {pdf1}")
    print(f"Wrote {p2} and {pdf2}")

    manifest = {
        "experiment": "Cross-Architecture Verification (Qwen2.5-0.5B vs TinyLlama-1.1B vs KIVI Table 1)",
        "raw_data": {
            "qwen_layer": str(QWEN_BC_LAYER),
            "qwen_model": str(QWEN_BC_MODEL),
            "tinyllama_all": str(LLAMA_ALL),
            "tinyllama_tensors": str(LLAMA_TENSORS),
        },
        "published_reference": "KIVI (Liu et al., ICML 2024), Table 1 (Llama-2-13B CoQA): 63.53, 52.93, 2.88, 2.80; clearly separated by vertical divider and axis label from local Top-1 agreement measurements",
        "figures": {
            "fig_e1_cross_arch_comparison": {"png": str(p1), "pdf": str(pdf1)},
            "fig_e2_tinyllama_heatmaps": {"png": str(p2), "pdf": str(pdf2)},
        },
    }
    (FIG_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
