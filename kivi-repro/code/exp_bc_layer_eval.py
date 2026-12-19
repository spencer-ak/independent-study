import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers.models.qwen2.modeling_qwen2 import repeat_kv

from quantize import fake_quantize_kv

BASE_DIR = Path(__file__).resolve().parent
EXP_A_DIR = BASE_DIR / "outputs" / "exp_a"
OUT_DIR = BASE_DIR / "outputs" / "exp_bc"

BITS_LIST = [2, 4, 8]
GROUP_MODES = {
    "full_axis": None,
    "g64": 64,
}

STRATEGIES = {
    "baseline": ("none", "none"),
    "k_tok_v_tok": ("per_token", "per_token"),
    "k_ch_v_ch": ("per_channel", "per_channel"),
    "k_tok_v_ch": ("per_token", "per_channel"),
    "k_ch_v_tok": ("per_channel", "per_token"),
    "k_ch_only": ("per_channel", "none"),
    "k_tok_only": ("per_token", "none"),
    "v_tok_only": ("none", "per_token"),
    "v_ch_only": ("none", "per_channel"),
}


def rel_frob(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((torch.linalg.norm(a - b) / (torch.linalg.norm(a) + 1e-12)).item())


def attn_divergences(a_true: torch.Tensor, a_hat: torch.Tensor) -> tuple[float, float, float]:
    eps = 1e-12
    p = a_true.clamp(min=eps)
    q = a_hat.clamp(min=eps)
    m = 0.5 * (p + q)
    kl = (a_true * (torch.log(p) - torch.log(q))).sum(dim=-1).mean().item()
    jsd = (
        0.5 * (a_true * (torch.log(p) - torch.log(m))).sum(dim=-1)
        + 0.5 * (a_hat * (torch.log(q) - torch.log(m))).sum(dim=-1)
    ).mean().item()
    tv = (0.5 * (a_true - a_hat).abs().sum(dim=-1)).mean().item()
    return float(tv), float(jsd), float(kl)


def eval_config(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    H_hf: torch.Tensor,
    bits: int,
    k_mode: str,
    v_mode: str,
    group_size,
) -> dict:
    num_layers, num_q_heads, seq_len, head_dim = Q.shape
    num_kv_heads = K.shape[1]
    num_kv_groups = num_q_heads // num_kv_heads
    scaling = head_dim ** -0.5

    causal_bool = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool))
    causal_mask = torch.full((seq_len, seq_len), float("-inf"), dtype=torch.float32)
    causal_mask = torch.triu(causal_mask, diagonal=1)

    per_layer = []
    for l in range(num_layers):
        q = Q[l]
        k = K[l]
        v = V[l]
        h_ref = H_hf[l]

        k_hat = fake_quantize_kv(k, bits=bits, mode=k_mode, group_size=group_size)
        v_hat = fake_quantize_kv(v, bits=bits, mode=v_mode, group_size=group_size)

        e_k = rel_frob(k, k_hat)
        e_v = rel_frob(v, v_hat)

        k_rep = repeat_kv(k.unsqueeze(0), num_kv_groups)[0]
        v_rep = repeat_kv(v.unsqueeze(0), num_kv_groups)[0]
        k_hat_rep = repeat_kv(k_hat.unsqueeze(0), num_kv_groups)[0]
        v_hat_rep = repeat_kv(v_hat.unsqueeze(0), num_kv_groups)[0]

        s_true = torch.matmul(q, k_rep.transpose(-2, -1)) * scaling
        s_hat = torch.matmul(q, k_hat_rep.transpose(-2, -1)) * scaling
        s_true_valid = s_true[:, causal_bool]
        s_hat_valid = s_hat[:, causal_bool]
        e_s = rel_frob(s_true_valid, s_hat_valid)

        a_true = torch.softmax(s_true + causal_mask.unsqueeze(0), dim=-1, dtype=torch.float32)
        a_hat = torch.softmax(s_hat + causal_mask.unsqueeze(0), dim=-1, dtype=torch.float32)
        e_a = rel_frob(a_true, a_hat)
        tv_a, jsd_a, kl_a = attn_divergences(a_true, a_hat)

        h_true = torch.matmul(a_true, v_rep)
        h_hat = torch.matmul(a_hat, v_hat_rep)
        e_h = rel_frob(h_true, h_hat)
        cos_h = float(torch.nn.functional.cosine_similarity(h_true, h_hat, dim=-1).mean().item())

        if k_mode == "none" and v_mode == "none":
            assert float((h_true - h_ref).abs().max().item()) < 1e-5

        per_layer.append({
            "layer": l,
            "E_K": e_k,
            "E_V": e_v,
            "E_S": e_s,
            "E_A": e_a,
            "TV_A": tv_a,
            "JSD_A": jsd_a,
            "KL_A": kl_a,
            "E_H": e_h,
            "cos_H": cos_h,
        })

    agg = {}
    for key in ["E_K", "E_V", "E_S", "E_A", "TV_A", "JSD_A", "KL_A", "E_H", "cos_H"]:
        vals = [r[key] for r in per_layer]
        agg[f"{key}_mean"] = float(np.mean(vals))
        agg[f"{key}_median"] = float(np.median(vals))
        agg[f"{key}_max"] = float(np.max(vals))
        agg[f"{key}_std"] = float(np.std(vals))

    return {"summary": agg, "per_layer": per_layer}


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tensors = torch.load(EXP_A_DIR / "qkv_science_prose.pt", weights_only=False)
    Q = tensors["Q"]
    K = tensors["K"]
    V = tensors["V"]
    H_hf = tensors["H_hf"]
    print(f"Loaded verified tensors: Q={tuple(Q.shape)}, K={tuple(K.shape)}, V={tuple(V.shape)}")

    results = {}
    for gname, gsize in GROUP_MODES.items():
        results[gname] = {}
        for bits in BITS_LIST:
            results[gname][str(bits)] = {}
            for sname, (k_mode, v_mode) in STRATEGIES.items():
                results[gname][str(bits)][sname] = eval_config(
                    Q, K, V, H_hf, bits=bits, k_mode=k_mode, v_mode=v_mode, group_size=gsize
                )

    out_path = OUT_DIR / "exp_bc_layer_metrics.json"
    payload = {
        "model_id": "Qwen/Qwen2.5-0.5B",
        "source_tensors": str(EXP_A_DIR / "qkv_science_prose.pt"),
        "seq_len": int(Q.shape[2]),
        "num_layers": int(Q.shape[0]),
        "num_q_heads": int(Q.shape[1]),
        "num_kv_heads": int(K.shape[1]),
        "head_dim": int(Q.shape[3]),
        "bits_list": BITS_LIST,
        "group_modes": GROUP_MODES,
        "strategies": STRATEGIES,
        "elapsed_sec": round(time.time() - t0, 2),
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved layer-level metrics -> {out_path} ({payload['elapsed_sec']}s)")

    main_strats = ["baseline", "k_ch_v_tok", "k_tok_v_tok", "k_ch_v_ch", "k_tok_v_ch"]
    ablation_strats = ["k_ch_only", "k_tok_only", "v_tok_only", "v_ch_only"]

    for gname in ["full_axis", "g64"]:
        print(f"\n================ LAYER-LEVEL RESULTS ({gname}, mean over 24 layers) ================")
        for bits in BITS_LIST:
            print(f"\n--- {bits}-bit ---")
            print(f"{'Strategy':<14} | {'E_K':>7} {'E_V':>7} | {'E_S':>7} {'E_A':>7} {'TV_A':>7} {'JSD_A':>7} | {'E_H':>7} {'cos_H':>7}")
            for sname in main_strats + ablation_strats:
                s = results[gname][str(bits)][sname]["summary"]
                print(
                    f"{sname:<14} | {s['E_K_mean']:7.4f} {s['E_V_mean']:7.4f} | "
                    f"{s['E_S_mean']:7.4f} {s['E_A_mean']:7.4f} {s['TV_A_mean']:7.4f} {s['JSD_A_mean']:7.4f} | "
                    f"{s['E_H_mean']:7.4f} {s['cos_H_mean']:7.4f}"
                )


if __name__ == "__main__":
    main()
