import json
from pathlib import Path

import numpy as np
import torch
from transformers.models.qwen2.modeling_qwen2 import repeat_kv

from quantize import fake_quantize_kv

BASE_DIR = Path(__file__).resolve().parent
EXP_A_DIR = BASE_DIR / "outputs" / "exp_a"
OUT_DIR = BASE_DIR / "outputs" / "exp_bc"


def rel_frob(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((torch.linalg.norm(a - b) / (torch.linalg.norm(a) + 1e-12)).item())


def main():
    t = torch.load(EXP_A_DIR / "qkv_science_prose.pt", weights_only=False)
    Q, K, V = t["Q"], t["K"], t["V"]
    L, Hq, T, D = Q.shape
    mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)

    per_layer = []
    for l in range(L):
        k_rep = repeat_kv(K[l].unsqueeze(0), 7)[0]
        v_rep = repeat_kv(V[l].unsqueeze(0), 7)[0]
        A = torch.softmax(torch.matmul(Q[l], k_rep.transpose(-2, -1)) * (D ** -0.5) + mask, dim=-1)
        h_true = torch.matmul(A, v_rep)

        rec = {
            "layer": l,
            "tok0_attn_mass": float(A[:, :, 0].mean().item()),
            "tok0_v_norm": float(v_rep[:, 0, :].norm(dim=-1).mean().item()),
            "rest_v_norm": float(v_rep[:, 1:, :].norm(dim=-1).mean().item()),
        }
        for gname, gsize in [("full_axis", None), ("g64", 64)]:
            rec[gname] = {}
            for bits in [2, 4, 8]:
                v_tok = fake_quantize_kv(V[l], bits, "per_token", gsize)
                v_ch = fake_quantize_kv(V[l], bits, "per_channel", gsize)
                v_tok_s0 = v_tok.clone()
                v_tok_s0[:, 0, :] = V[l][:, 0, :]
                v_ch_s0 = v_ch.clone()
                v_ch_s0[:, 0, :] = V[l][:, 0, :]

                vt_rep = repeat_kv(v_tok.unsqueeze(0), 7)[0]
                vc_rep = repeat_kv(v_ch.unsqueeze(0), 7)[0]
                vts_rep = repeat_kv(v_tok_s0.unsqueeze(0), 7)[0]
                vcs_rep = repeat_kv(v_ch_s0.unsqueeze(0), 7)[0]

                dv_tok = v_rep - vt_rep
                dv_ch = v_rep - vc_rep
                h_err_tok = torch.matmul(A, dv_tok)
                h_err_ch = torch.matmul(A, dv_ch)
                c0_tok = A[:, :, 0:1] * dv_tok[:, 0:1, :]
                c0_ch = A[:, :, 0:1] * dv_ch[:, 0:1, :]

                rec[gname][str(bits)] = {
                    "E_V_tok": rel_frob(V[l], v_tok),
                    "E_V_ch": rel_frob(V[l], v_ch),
                    "E_H_tok": rel_frob(h_true, torch.matmul(A, vt_rep)),
                    "E_H_ch": rel_frob(h_true, torch.matmul(A, vc_rep)),
                    "E_V_tok_protect0": rel_frob(V[l], v_tok_s0),
                    "E_V_ch_protect0": rel_frob(V[l], v_ch_s0),
                    "E_H_tok_protect0": rel_frob(h_true, torch.matmul(A, vts_rep)),
                    "E_H_ch_protect0": rel_frob(h_true, torch.matmul(A, vcs_rep)),
                    "tok0_dv_norm_tok": float(dv_tok[:, 0, :].norm(dim=-1).mean().item()),
                    "tok0_dv_norm_ch": float(dv_ch[:, 0, :].norm(dim=-1).mean().item()),
                    "tok0_err_share_tok": float((c0_tok.norm() / (h_err_tok.norm() + 1e-12)).item()),
                    "tok0_err_share_ch": float((c0_ch.norm() / (h_err_ch.norm() + 1e-12)).item()),
                }
        per_layer.append(rec)

    summary = {
        "mean_tok0_attn_mass": float(np.mean([r["tok0_attn_mass"] for r in per_layer])),
        "max_tok0_attn_mass": float(np.max([r["tok0_attn_mass"] for r in per_layer])),
        "mean_tok0_v_norm": float(np.mean([r["tok0_v_norm"] for r in per_layer])),
        "mean_rest_v_norm": float(np.mean([r["rest_v_norm"] for r in per_layer])),
    }
    for gname in ["full_axis", "g64"]:
        summary[gname] = {}
        for bits in ["2", "4", "8"]:
            keys = list(per_layer[0][gname][bits].keys())
            summary[gname][bits] = {
                k: float(np.mean([r[gname][bits][k] for r in per_layer])) for k in keys
            }

    out_path = OUT_DIR / "exp_c_sink_paradox.json"
    out_path.write_text(json.dumps({"summary": summary, "per_layer": per_layer}, indent=2))
    print(f"Saved sink-paradox counterfactual -> {out_path}")


if __name__ == "__main__":
    main()
