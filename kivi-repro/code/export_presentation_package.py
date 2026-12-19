import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.models.llama.modeling_llama import repeat_kv

from exp_a_extract_and_analyze import PROMPTS, SEQ_LEN
from quantize import fake_quantize_kv

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "presentation_package"
FIG_OUT = PKG / "figures"
DATA_OUT = PKG / "data"
CODE_OUT = PKG / "code"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def compute_tinyllama_layer4_multisink() -> dict:
    t = torch.load(ROOT / "outputs" / "exp_e_tinyllama" / "qkv_science_prose.pt", weights_only=False)
    tok = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama_v1.1", local_files_only=True)
    ids = tok(PROMPTS["science_prose"], truncation=True, max_length=SEQ_LEN)["input_ids"]
    tok_strs = [tok.decode([i]) for i in ids]

    Q, K, V = t["Q"], t["K"], t["V"]
    l = 4
    T, D = Q.shape[2], Q.shape[3]
    groups = Q.shape[1] // K.shape[1]
    mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)

    k_rep = repeat_kv(K[l].unsqueeze(0), groups)[0]
    v_rep = repeat_kv(V[l].unsqueeze(0), groups)[0]
    A = torch.softmax(torch.matmul(Q[l], k_rep.transpose(-2, -1)) * (D ** -0.5) + mask, dim=-1)
    h_true = torch.matmul(A, v_rep)

    v_norms = V[l].norm(dim=-1)
    attn_recv = A.mean(dim=1).reshape(K.shape[1], groups, T).mean(dim=1)

    vt = fake_quantize_kv(V[l], 2, "per_token", 64)
    vc = fake_quantize_kv(V[l], 2, "per_channel", 64)
    vt_rep = repeat_kv(vt.unsqueeze(0), groups)[0]
    vc_rep = repeat_kv(vc.unsqueeze(0), groups)[0]

    dvt = v_rep - vt_rep
    dvc = v_rep - vc_rep

    heads = []
    for h in range(K.shape[1]):
        top_a = torch.topk(attn_recv[h], 5)
        heads.append({
            "kv_head": h,
            "median_v_norm": float(v_norms[h].median().item()),
            "top5_attended_tokens": [
                {
                    "token_idx": int(idx),
                    "token_str": tok_strs[int(idx)],
                    "mean_attn_weight": float(val),
                    "v_norm": float(v_norms[h, int(idx)].item()),
                    "dv_norm_per_token_2bit_g64": float((V[l][h, int(idx)] - vt[h, int(idx)]).norm().item()),
                    "dv_norm_per_channel_2bit_g64": float((V[l][h, int(idx)] - vc[h, int(idx)]).norm().item()),
                }
                for idx, val in zip(top_a.indices.tolist(), top_a.values.tolist())
            ],
            "top3_combined_attn_mass": float(top_a.values[:3].sum().item()),
        })

    # Counterfactual: protect tokens {0, 1, 43} in Layer 4
    vc_prot = vc.clone()
    vt_prot = vt.clone()
    for idx in (0, 1, 43):
        vc_prot[:, idx, :] = V[l][:, idx, :]
        vt_prot[:, idx, :] = V[l][:, idx, :]

    eh_tok = float((torch.matmul(A, dvt).norm() / h_true.norm()).item())
    eh_ch = float((torch.matmul(A, dvc).norm() / h_true.norm()).item())
    eh_tok_p3 = float((torch.matmul(A, v_rep - repeat_kv(vt_prot.unsqueeze(0), groups)[0]).norm() / h_true.norm()).item())
    eh_ch_p3 = float((torch.matmul(A, v_rep - repeat_kv(vc_prot.unsqueeze(0), groups)[0]).norm() / h_true.norm()).item())

    return {
        "model_id": "TinyLlama/TinyLlama_v1.1",
        "layer": l,
        "bits": 2,
        "group_size": 64,
        "ratio_norm_H_over_V": float((h_true.norm() / v_rep.norm()).item()),
        "ratio_norm_AdV_over_dV_per_token": float((torch.matmul(A, dvt).norm() / dvt.norm()).item()),
        "ratio_norm_AdV_over_dV_per_channel": float((torch.matmul(A, dvc).norm() / dvc.norm()).item()),
        "E_V_per_token": float((dvt.norm() / v_rep.norm()).item()),
        "E_V_per_channel": float((dvc.norm() / v_rep.norm()).item()),
        "E_H_per_token": eh_tok,
        "E_H_per_channel": eh_ch,
        "E_H_per_token_protect_0_1_43": eh_tok_p3,
        "E_H_per_channel_protect_0_1_43": eh_ch_p3,
        "mean_dv_tok0_per_token": float((V[l][:, 0] - vt[:, 0]).norm(dim=-1).mean().item()),
        "mean_dv_tok0_per_channel": float((V[l][:, 0] - vc[:, 0]).norm(dim=-1).mean().item()),
        "mean_dv_tok43_per_token": float((V[l][:, 43] - vt[:, 43]).norm(dim=-1).mean().item()),
        "mean_dv_tok43_per_channel": float((V[l][:, 43] - vc[:, 43]).norm(dim=-1).mean().item()),
        "heads": heads,
    }


def main():
    for d in (PKG, FIG_OUT, DATA_OUT, CODE_OUT):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy all verified figures (PNG + PDF)
    fig_sources = [
        ROOT / "outputs" / "exp_a" / "figures" / "fig_a1_kv_heatmaps_repro",
        ROOT / "outputs" / "exp_a" / "figures" / "fig_a2_all_layers_geometry",
        ROOT / "outputs" / "exp_a" / "figures" / "fig_a3_marginal_deep_dive_l14",
        ROOT / "outputs" / "exp_bc" / "figures" / "fig_bc1_error_cascade",
        ROOT / "outputs" / "exp_bc" / "figures" / "fig_bc2_matrix_vs_attention_paradox",
        ROOT / "outputs" / "exp_bc" / "figures" / "fig_bc3_model_level_eval",
        ROOT / "outputs" / "exp_e_tinyllama" / "figures" / "fig_e1_cross_arch_comparison",
        ROOT / "outputs" / "exp_e_tinyllama" / "figures" / "fig_e2_tinyllama_heatmaps",
    ]
    copied_figs = {}
    for stem in fig_sources:
        for ext in (".png", ".pdf"):
            src = stem.with_suffix(ext)
            dst = FIG_OUT / src.name
            shutil.copy2(src, dst)
        copied_figs[stem.name] = {
            "png": f"figures/{stem.name}.png",
            "pdf": f"figures/{stem.name}.pdf",
        }

    # 2. Copy all raw JSON metrics + compute TinyLlama L4 multi-sink JSON
    json_copies = [
        (ROOT / "outputs" / "exp_a" / "exp_a_metrics.json", DATA_OUT / "exp_a_metrics_qwen25.json"),
        (ROOT / "outputs" / "exp_bc" / "exp_bc_layer_metrics.json", DATA_OUT / "exp_bc_layer_metrics_qwen25.json"),
        (ROOT / "outputs" / "exp_bc" / "exp_c_model_metrics.json", DATA_OUT / "exp_c_model_metrics_qwen25.json"),
        (ROOT / "outputs" / "exp_bc" / "exp_c_sink_paradox.json", DATA_OUT / "exp_c_sink_paradox_qwen25.json"),
        (ROOT / "outputs" / "exp_d" / "generation_demo_qwen25_05b.json", DATA_OUT / "exp_d_generation_demo_qwen25.json"),
        (ROOT / "outputs" / "exp_e_tinyllama" / "tinyllama_cross_arch_metrics.json", DATA_OUT / "exp_e_tinyllama_cross_arch_metrics.json"),
    ]
    for src, dst in json_copies:
        shutil.copy2(src, dst)

    l4_multisink = compute_tinyllama_layer4_multisink()
    (DATA_OUT / "exp_e_tinyllama_layer4_multisink.json").write_text(json.dumps(l4_multisink, indent=2))

    # 3. Load JSONs and export clean CSV tables
    qwen_a = json.loads((DATA_OUT / "exp_a_metrics_qwen25.json").read_text())
    qwen_bc_layer = json.loads((DATA_OUT / "exp_bc_layer_metrics_qwen25.json").read_text())
    qwen_c_model = json.loads((DATA_OUT / "exp_c_model_metrics_qwen25.json").read_text())
    qwen_sink = json.loads((DATA_OUT / "exp_c_sink_paradox_qwen25.json").read_text())
    qwen_gen = json.loads((DATA_OUT / "exp_d_generation_demo_qwen25.json").read_text())
    llama_all = json.loads((DATA_OUT / "exp_e_tinyllama_cross_arch_metrics.json").read_text())

    # CSV 1: Experiment A Summary across models, prompts, tensors, views
    exp_a_rows = []
    for model_name, prompt_dict in [("Qwen2.5-0.5B", qwen_a["prompts"]), ("TinyLlama-1.1B", llama_all["exp_a"])]:
        for pname, pdata in prompt_dict.items():
            for tname in ("K", "K_pre", "V"):
                sink = pdata["summary"][tname]["sink"]
                for view in ("all_tokens", "excl_token0"):
                    s = pdata["summary"][tname][view]
                    exp_a_rows.append({
                        "model": model_name,
                        "prompt": pname,
                        "tensor": tname,
                        "view": view,
                        "max_abs": round(s["max_abs_across_all"], 4),
                        "median_p99_abs": round(s["median_p99_abs"], 4),
                        "rms_range_per_channel_full": round(s["mean_per_channel_range_rms"], 4),
                        "rms_range_per_channel_g64": round(s["mean_per_channel_g64_range_rms"], 4),
                        "rms_range_per_token": round(s["mean_per_token_range_rms"], 4),
                        "median_rms_ratio_tok_over_ch_full": round(s["median_rms_range_ratio_tok_over_ch"], 4),
                        "median_rms_ratio_tok_over_ch_g64": round(s["median_rms_range_ratio_tok_over_ch_g64"], 4),
                        "frac_heads_ch_beats_tok_full": round(s["frac_heads_ch_beats_tok_rms"], 4),
                        "frac_heads_ch_beats_tok_g64": round(s["frac_heads_ch_g64_beats_tok_rms"], 4),
                        "median_ch_outlier_ratio": round(s["median_ch_outlier_ratio"], 4),
                        "mean_r2_channel": round(s["mean_r2_channel"], 4),
                        "mean_r2_token": round(s["mean_r2_token"], 4),
                        "sink_tok0_over_rest_rms_median": round(sink["median_tok0_rms_over_rest"], 4),
                    })
    write_csv(DATA_OUT / "table_exp_a_summary.csv", list(exp_a_rows[0].keys()), exp_a_rows)

    # CSV 2 & 3: Per-layer/head Exp A stats (science_prose) for Qwen2.5 and TinyLlama
    for fname, recs in [
        ("table_exp_a_per_layer_qwen25.csv", qwen_a["prompts"]["science_prose"]["records"]),
        ("table_exp_a_per_layer_tinyllama.csv", llama_all["exp_a"]["science_prose"]["records"]),
    ]:
        rows = []
        for r in recs:
            k = r["K"]["all_tokens"]
            v = r["V"]["all_tokens"]
            rows.append({
                "layer": r["layer"],
                "kv_head": r["kv_head"],
                "K_max_abs": round(k["abs_max"], 4),
                "K_p99_abs": round(k["abs_p99"], 4),
                "K_rms_range_ch_full": round(k["per_channel_range_rms"], 4),
                "K_rms_range_ch_g64": round(k["per_channel_g64_range_rms"], 4),
                "K_rms_range_tok": round(k["per_token_range_rms"], 4),
                "K_r2_channel": round(k["r2_channel"], 4),
                "K_ch_outlier_ratio": round(k["ch_mean_abs_max_over_median"], 4),
                "K_top3_channels": ";".join(map(str, k["top3_channels"])),
                "V_max_abs": round(v["abs_max"], 4),
                "V_p99_abs": round(v["abs_p99"], 4),
                "V_rms_range_ch_full": round(v["per_channel_range_rms"], 4),
                "V_rms_range_ch_g64": round(v["per_channel_g64_range_rms"], 4),
                "V_rms_range_tok": round(v["per_token_range_rms"], 4),
                "V_r2_channel": round(v["r2_channel"], 4),
                "V_ch_outlier_ratio": round(v["ch_mean_abs_max_over_median"], 4),
            })
        write_csv(DATA_OUT / fname, list(rows[0].keys()), rows)

    # CSV 4: Experiments B & C layer-level results (both models, both group modes, all 9 strategies, 2/4/8 bits)
    bc_rows = []
    strat_order = [
        "baseline", "k_ch_v_tok", "k_tok_v_tok", "k_ch_v_ch", "k_tok_v_ch",
        "k_ch_only", "k_tok_only", "v_tok_only", "v_ch_only",
    ]
    for model_name, res_dict in [("Qwen2.5-0.5B", qwen_bc_layer["results"]), ("TinyLlama-1.1B", llama_all["exp_bc_layer"])]:
        for gmode in ("full_axis", "g64"):
            for bits in ("2", "4", "8"):
                for sname in strat_order:
                    s = res_dict[gmode][bits][sname]["summary"]
                    bc_rows.append({
                        "model": model_name,
                        "group_mode": gmode,
                        "bits": int(bits),
                        "strategy": sname,
                        "E_K_mean": round(s["E_K_mean"], 5),
                        "E_V_mean": round(s["E_V_mean"], 5),
                        "E_S_mean": round(s["E_S_mean"], 5),
                        "E_A_mean": round(s["E_A_mean"], 5),
                        "TV_A_mean": round(s["TV_A_mean"], 5),
                        "JSD_A_mean": round(s["JSD_A_mean"], 5),
                        "KL_A_mean": round(s["KL_A_mean"], 5),
                        "E_H_mean": round(s["E_H_mean"], 5),
                        "E_H_std": round(s["E_H_std"], 5),
                        "cos_H_mean": round(s["cos_H_mean"], 5),
                    })
    write_csv(DATA_OUT / "table_exp_bc_layer_results.csv", list(bc_rows[0].keys()), bc_rows)

    # CSV 5: Model-level Experiment C results (both models, causal_prefill + full_seq)
    m_rows = []
    m_strats = ["baseline", "k_ch_v_tok", "k_tok_v_tok", "k_ch_v_ch", "k_tok_v_ch"]
    for eval_regime, rdict in [("causal_prefill", qwen_c_model["causal_prefill"]), ("full_seq", qwen_c_model["full_seq"])]:
        for gmode in ("full_axis", "g64"):
            for bits in ("2", "4", "8"):
                for sname in m_strats:
                    a = rdict[gmode][bits][sname]["aggregate"]
                    m_rows.append({
                        "model": "Qwen2.5-0.5B",
                        "eval_regime": eval_regime,
                        "group_mode": gmode,
                        "bits": int(bits),
                        "strategy": sname,
                        "n_positions": a["n_positions"],
                        "ppl": round(a["ppl"], 4),
                        "mean_nll": round(a["mean_nll"], 5),
                        "delta_nll": round(a["delta_nll"], 5),
                        "kl_mean": round(a["kl_mean"], 5),
                        "kl_median": round(a["kl_median"], 5),
                        "jsd_mean": round(a["jsd_mean"], 5),
                        "tv_mean": round(a["tv_mean"], 5),
                        "top1_agree": round(a["top1_agree"], 5),
                        "top5_overlap": round(a["top5_overlap"], 5),
                    })
    for gmode in ("full_axis", "g64"):
        for bits in ("2", "4", "8"):
            for sname in m_strats:
                a = llama_all["exp_c_causal_prefill"][gmode][bits][sname]["aggregate"]
                m_rows.append({
                    "model": "TinyLlama-1.1B",
                    "eval_regime": "causal_prefill",
                    "group_mode": gmode,
                    "bits": int(bits),
                    "strategy": sname,
                    "n_positions": a["n_positions"],
                    "ppl": round(a["ppl"], 4),
                    "mean_nll": round(a["mean_nll"], 5),
                    "delta_nll": round(a["delta_nll"], 5),
                    "kl_mean": round(a["kl_mean"], 5),
                    "kl_median": round(a["kl_median"], 5),
                    "jsd_mean": round(a["jsd_mean"], 5),
                    "tv_mean": round(a["tv_mean"], 5),
                    "top1_agree": round(a["top1_agree"], 5),
                    "top5_overlap": round(a["top5_overlap"], 5),
                })
    for bits in ("2", "4"):
        for sname in m_strats:
            a = llama_all["exp_c_full_seq_g64"][bits][sname]["aggregate"]
            m_rows.append({
                "model": "TinyLlama-1.1B",
                "eval_regime": "full_seq",
                "group_mode": "g64",
                "bits": int(bits),
                "strategy": sname,
                "n_positions": a["n_positions"],
                "ppl": round(a["ppl"], 4),
                "mean_nll": round(a["mean_nll"], 5),
                "delta_nll": round(a["delta_nll"], 5),
                "kl_mean": round(a["kl_mean"], 5),
                "kl_median": round(a["kl_median"], 5),
                "jsd_mean": round(a["jsd_mean"], 5),
                "tv_mean": round(a["tv_mean"], 5),
                "top1_agree": round(a["top1_agree"], 5),
                "top5_overlap": round(a["top5_overlap"], 5),
            })
    write_csv(DATA_OUT / "table_exp_c_model_results.csv", list(m_rows[0].keys()), m_rows)

    # CSV 6: Sink paradox summary (both models)
    sp_rows = []
    for model_name, sp in [("Qwen2.5-0.5B", qwen_sink["summary"]), ("TinyLlama-1.1B", llama_all["sink_paradox"]["summary"])]:
        for gmode in ("full_axis", "g64"):
            for bits in ("2", "4"):
                s = sp[gmode][bits]
                sp_rows.append({
                    "model": model_name,
                    "group_mode": gmode,
                    "bits": int(bits),
                    "mean_tok0_attn_mass": round(sp["mean_tok0_attn_mass"], 4),
                    "max_tok0_attn_mass": round(sp["max_tok0_attn_mass"], 4),
                    "mean_tok0_v_norm": round(sp["mean_tok0_v_norm"], 4),
                    "mean_rest_v_norm": round(sp["mean_rest_v_norm"], 4),
                    "E_V_tok": round(s["E_V_tok"], 5),
                    "E_V_ch": round(s["E_V_ch"], 5),
                    "E_H_tok": round(s["E_H_tok"], 5),
                    "E_H_ch": round(s["E_H_ch"], 5),
                    "E_H_tok_protect0": round(s["E_H_tok_protect0"], 5),
                    "E_H_ch_protect0": round(s["E_H_ch_protect0"], 5),
                    "tok0_dv_norm_tok": round(s["tok0_dv_norm_tok"], 5),
                    "tok0_dv_norm_ch": round(s["tok0_dv_norm_ch"], 5),
                    "tok0_err_share_tok": round(s["tok0_err_share_tok"], 5),
                    "tok0_err_share_ch": round(s["tok0_err_share_ch"], 5),
                })
    write_csv(DATA_OUT / "table_exp_c_sink_paradox.csv", list(sp_rows[0].keys()), sp_rows)

    # CSV 7: Generation demo outputs
    gen_rows = []
    for pname, d in qwen_gen["demos"].items():
        for bits in ("2", "4"):
            for sname in m_strats:
                r = d["runs"][bits][sname]
                gen_rows.append({
                    "prompt": pname,
                    "prefix_cache_tokens": d["prefix_cache_tokens"],
                    "bits": int(bits),
                    "strategy": sname,
                    "generated_tokens": r["generated_tokens"],
                    "exact_prefix_match_tokens": r["exact_prefix_match_tokens"],
                    "position_agreement_vs_fp32": r["position_agreement_vs_fp32"],
                    "generated_text": r["generated_text"],
                })
    write_csv(DATA_OUT / "table_exp_d_generation_demo.csv", list(gen_rows[0].keys()), gen_rows)

    # 4. Copy all code scripts + write pinned requirements
    scripts = [
        "quantize.py",
        "test_quantize.py",
        "exp_a_extract_and_analyze.py",
        "exp_a_plot.py",
        "exp_bc_layer_eval.py",
        "exp_c_sink_paradox.py",
        "exp_c_model_eval.py",
        "exp_bc_plot.py",
        "exp_d_generation_demo.py",
        "exp_e_tinyllama_cross_arch.py",
        "exp_e_plot.py",
    ]
    for s in scripts:
        shutil.copy2(ROOT / s, CODE_OUT / s)

    (CODE_OUT / "requirements_pinned.txt").write_text(
        "\n".join([
            "torch==2.14.1",
            "transformers==4.57.6",
            "numpy==1.26.4",
            "scipy==1.17.1",
            "matplotlib==3.10.8",
            "pillow==13.0.0",
            "safetensors==0.8.0",
            "tokenizers==0.22.2",
            "huggingface-hub==0.36.2",
        ]) + "\n"
    )

    (FIG_OUT / "figures_manifest.json").write_text(json.dumps({
        "figures": copied_figs,
        "format_details": "300 DPI PNG with opaque white background + vector PDF with Type 42 embedded TrueType fonts",
    }, indent=2))

    print("Exported presentation_package successfully.")
    print("TinyLlama Layer 4 multi-sink counterfactual:")
    print(f"  ||H||/||V|| = {l4_multisink['ratio_norm_H_over_V']:.4f}")
    print(f"  ||A dV||/||dV||: per-tok={l4_multisink['ratio_norm_AdV_over_dV_per_token']:.4f}, per-ch={l4_multisink['ratio_norm_AdV_over_dV_per_channel']:.4f}")
    print(f"  E_H all tokens: per-tok={l4_multisink['E_H_per_token']:.4f}, per-ch={l4_multisink['E_H_per_channel']:.4f}")
    print(f"  E_H protect {{0,1,43}}: per-tok={l4_multisink['E_H_per_token_protect_0_1_43']:.4f}, per-ch={l4_multisink['E_H_per_channel_protect_0_1_43']:.4f}")
    print(f"  ||dV[0]||: per-tok={l4_multisink['mean_dv_tok0_per_token']:.2e}, per-ch={l4_multisink['mean_dv_tok0_per_channel']:.4f}")
    print(f"  ||dV[43]||: per-tok={l4_multisink['mean_dv_tok43_per_token']:.4f}, per-ch={l4_multisink['mean_dv_tok43_per_channel']:.4f}")


if __name__ == "__main__":
    main()
