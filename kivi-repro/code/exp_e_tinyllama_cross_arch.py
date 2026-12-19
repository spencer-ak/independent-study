from contextlib import contextmanager
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.llama import modeling_llama
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

from exp_a_extract_and_analyze import (
    GROUP_SIZE,
    PROMPTS,
    SEED,
    SEQ_LEN,
    analyze_captured,
    summarize_records,
)
from exp_bc_layer_eval import BITS_LIST, GROUP_MODES, STRATEGIES as LAYER_STRATEGIES, eval_config
from exp_c_model_eval import PREFILL_LEN, distribution_metrics, quantize_dynamic_cache
from quantize import fake_quantize_kv

MODEL_ID = "TinyLlama/TinyLlama_v1.1"
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs" / "exp_e_tinyllama"

MODEL_STRATEGIES = {
    "baseline": ("none", "none"),
    "k_ch_v_tok": ("per_channel", "per_token"),
    "k_tok_v_tok": ("per_token", "per_token"),
    "k_ch_v_ch": ("per_channel", "per_channel"),
    "k_tok_v_ch": ("per_token", "per_channel"),
}

_ORIG_LLAMA_EAGER = modeling_llama.eager_attention_forward


@contextmanager
def patched_llama_eager_kv_quant(bits, k_mode: str, v_mode: str, group_size):
    def wrapped(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        k_q = fake_quantize_kv(key, bits=bits, mode=k_mode, group_size=group_size)
        v_q = fake_quantize_kv(value, bits=bits, mode=v_mode, group_size=group_size)
        return _ORIG_LLAMA_EAGER(
            module, query, k_q, v_q, attention_mask, scaling=scaling, dropout=dropout, **kwargs
        )

    modeling_llama.eager_attention_forward = wrapped
    try:
        yield
    finally:
        modeling_llama.eager_attention_forward = _ORIG_LLAMA_EAGER


def rel_frob(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((torch.linalg.norm(a - b) / (torch.linalg.norm(a) + 1e-12)).item())


def extract_and_verify(model, tokenizer, prompt_text: str, seq_len: int):
    enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=seq_len)
    input_ids = enc["input_ids"]
    actual_len = int(input_ids.shape[1])
    if actual_len < seq_len:
        raise ValueError(f"Prompt tokenized to {actual_len} < {seq_len} tokens")
    tokens = [tokenizer.decode([tid]) for tid in input_ids[0].tolist()]

    cfg = model.config
    num_layers = cfg.num_hidden_layers
    num_q_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.hidden_size // num_q_heads
    num_kv_groups = num_q_heads // num_kv_heads
    scaling = head_dim ** -0.5

    captured = {l: {} for l in range(num_layers)}
    hooks = []

    def make_attn_pre_hook(layer_idx: int):
        def hook(module, args, kwargs):
            hidden_states = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            pos_emb = kwargs["position_embeddings"] if "position_embeddings" in kwargs else args[1]
            cos, sin = pos_emb
            bsz, q_len, _ = hidden_states.shape
            hidden_shape = (bsz, q_len, -1, module.head_dim)
            q = module.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k_pre = module.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            v = module.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            q_rope, k_rope = apply_rotary_pos_emb(q, k_pre, cos, sin)
            captured[layer_idx]["Q"] = q_rope[0].detach().cpu()
            captured[layer_idx]["K_pre"] = k_pre[0].detach().cpu()
            captured[layer_idx]["K"] = k_rope[0].detach().cpu()
            captured[layer_idx]["V"] = v[0].detach().cpu()
        return hook

    def make_oproj_pre_hook(layer_idx: int):
        def hook(module, args):
            attn_out_flat = args[0]
            bsz, q_len, _ = attn_out_flat.shape
            h_hf = attn_out_flat.view(bsz, q_len, num_q_heads, head_dim).transpose(1, 2)
            captured[layer_idx]["H_hf"] = h_hf[0].detach().cpu()
        return hook

    for layer_idx, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(make_attn_pre_hook(layer_idx), with_kwargs=True))
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(make_oproj_pre_hook(layer_idx)))

    try:
        with torch.no_grad():
            outputs = model(input_ids=input_ids, use_cache=True, output_attentions=False)
    finally:
        for h in hooks:
            h.remove()

    legacy_cache = outputs.past_key_values.to_legacy_cache()
    causal_mask = torch.triu(torch.full((actual_len, actual_len), float("-inf"), dtype=torch.float32), diagonal=1)

    max_h_err = 0.0
    for layer_idx in range(num_layers):
        cache_k = legacy_cache[layer_idx][0][0].detach().cpu()
        cache_v = legacy_cache[layer_idx][1][0].detach().cpu()
        q = captured[layer_idx]["Q"]
        k = captured[layer_idx]["K"]
        v = captured[layer_idx]["V"]
        h_hf = captured[layer_idx]["H_hf"]

        assert float((k - cache_k).abs().max().item()) < 1e-6
        assert float((v - cache_v).abs().max().item()) < 1e-6

        k_rep = repeat_kv(k.unsqueeze(0), num_kv_groups)[0]
        v_rep = repeat_kv(v.unsqueeze(0), num_kv_groups)[0]
        scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scaling + causal_mask.unsqueeze(0)
        attn_probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        h_manual = torch.matmul(attn_probs, v_rep)
        err = float((h_manual - h_hf).abs().max().item())
        max_h_err = max(max_h_err, err)
        assert err < 1e-4, f"Layer {layer_idx} manual attention mismatch: {err}"

    return captured, max_h_err, input_ids, tokens


def run_sink_paradox(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> dict:
    L, Hq, T, D = Q.shape
    Hkv = K.shape[1]
    groups = Hq // Hkv
    mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)

    per_layer = []
    for l in range(L):
        k_rep = repeat_kv(K[l].unsqueeze(0), groups)[0]
        v_rep = repeat_kv(V[l].unsqueeze(0), groups)[0]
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
            for bits in [2, 4]:
                v_tok = fake_quantize_kv(V[l], bits, "per_token", gsize)
                v_ch = fake_quantize_kv(V[l], bits, "per_channel", gsize)
                v_tok_s0 = v_tok.clone(); v_tok_s0[:, 0, :] = V[l][:, 0, :]
                v_ch_s0 = v_ch.clone(); v_ch_s0[:, 0, :] = V[l][:, 0, :]

                vt_rep = repeat_kv(v_tok.unsqueeze(0), groups)[0]
                vc_rep = repeat_kv(v_ch.unsqueeze(0), groups)[0]
                vts_rep = repeat_kv(v_tok_s0.unsqueeze(0), groups)[0]
                vcs_rep = repeat_kv(v_ch_s0.unsqueeze(0), groups)[0]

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
        for bits in ["2", "4"]:
            keys = list(per_layer[0][gname][bits].keys())
            summary[gname][bits] = {k: float(np.mean([r[gname][bits][k] for r in per_layer])) for k in keys}
    return {"summary": summary, "per_layer": per_layer}


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {MODEL_ID} (FP32, eager attention, CPU)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    cfg = model.config
    num_layers = cfg.num_hidden_layers
    num_q_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = cfg.hidden_size // num_q_heads
    print(
        f"Loaded {MODEL_ID}: layers={num_layers}, Q={num_q_heads}, KV={num_kv_heads}, "
        f"head_dim={head_dim}, attn_bias={getattr(cfg, 'attention_bias', False)}, rope_theta={cfg.rope_theta}"
    )

    # ---- PART 1: Experiment A extraction & verification ----
    exp_a_prompts = {}
    prompt_inputs = {}
    primary_tensors = None

    for pname, ptext in PROMPTS.items():
        captured, max_h_err, input_ids, tokens = extract_and_verify(model, tokenizer, ptext, SEQ_LEN)
        prompt_inputs[pname] = input_ids
        records = analyze_captured(captured, num_layers, num_kv_heads)
        summary = summarize_records(records)
        exp_a_prompts[pname] = {
            "max_attn_h_abs_err": max_h_err,
            "first_5_tokens": tokens[:5],
            "summary": summary,
            "records": records,
        }
        print(f"  [PASS] Exp A {pname}: max|H_manual - H_hf|={max_h_err:.2e}, first_tok={tokens[0]!r}")
        if pname == "science_prose":
            primary_tensors = {
                "Q": torch.stack([captured[l]["Q"] for l in range(num_layers)], dim=0),
                "K_pre": torch.stack([captured[l]["K_pre"] for l in range(num_layers)], dim=0),
                "K": torch.stack([captured[l]["K"] for l in range(num_layers)], dim=0),
                "V": torch.stack([captured[l]["V"] for l in range(num_layers)], dim=0),
                "H_hf": torch.stack([captured[l]["H_hf"] for l in range(num_layers)], dim=0),
            }

    torch.save(primary_tensors, OUT_DIR / "qkv_science_prose.pt")

    # ---- PART 2: Experiments B & C layer-level + Sink Paradox ----
    print("\nRunning layer-level Experiments B & C + sink-paradox counterfactual...")
    Q, K, V, H_hf = primary_tensors["Q"], primary_tensors["K"], primary_tensors["V"], primary_tensors["H_hf"]
    layer_results = {}
    for gname, gsize in GROUP_MODES.items():
        layer_results[gname] = {}
        for bits in BITS_LIST:
            layer_results[gname][str(bits)] = {}
            for sname, (k_mode, v_mode) in LAYER_STRATEGIES.items():
                layer_results[gname][str(bits)][sname] = eval_config(
                    Q, K, V, H_hf, bits=bits, k_mode=k_mode, v_mode=v_mode, group_size=gsize
                )
    sink_paradox = run_sink_paradox(Q, K, V)

    # ---- PART 3: Model-level Causal Prefill Cache + 2-bit/4-bit Full-Seq ----
    print("\nRunning model-level Experiment C (causal prefill cache + 2-bit/4-bit full-seq)...")
    ref_full_logits, ref_cont_logits, prefill_caches = {}, {}, {}
    with torch.no_grad():
        for pname, ids in prompt_inputs.items():
            out_full = model(input_ids=ids, use_cache=False)
            ref_full_logits[pname] = out_full.logits[0, :-1].detach().clone()

            out_pre = model(input_ids=ids[:, :PREFILL_LEN], use_cache=True)
            prefill_caches[pname] = out_pre.past_key_values
            cache_copy = quantize_dynamic_cache(out_pre.past_key_values, None, "none", "none", None)
            out_cont = model(input_ids=ids[:, PREFILL_LEN:], past_key_values=cache_copy, use_cache=True)
            cont_logits = torch.cat([out_pre.logits[0, -1:], out_cont.logits[0, :-1]], dim=0)
            ref_cont_logits[pname] = cont_logits.detach().clone()
            split_err = float((cont_logits - ref_full_logits[pname][PREFILL_LEN - 1 :]).abs().max().item())
            assert split_err < 1e-4, f"Prefill+cont mismatch: {split_err}"

        with patched_llama_eager_kv_quant(None, "none", "none", None):
            chk = model(input_ids=prompt_inputs["science_prose"], use_cache=False)
            assert float((chk.logits[0, :-1] - ref_full_logits["science_prose"]).abs().max().item()) == 0.0

    causal_results = {}
    full_seq_g64_results = {}

    for gname, gsize in GROUP_MODES.items():
        causal_results[gname] = {}
        for bits in BITS_LIST:
            causal_results[gname][str(bits)] = {}
            for sname, (k_mode, v_mode) in MODEL_STRATEGIES.items():
                all_r, all_q, all_t = [], [], []
                with torch.no_grad():
                    for pname, ids in prompt_inputs.items():
                        q_cache = quantize_dynamic_cache(
                            prefill_caches[pname], bits=bits, k_mode=k_mode, v_mode=v_mode, group_size=gsize
                        )
                        out_c = model(input_ids=ids[:, PREFILL_LEN:], past_key_values=q_cache, use_cache=True)
                        all_q.append(out_c.logits[0, :-1])
                        all_r.append(ref_cont_logits[pname][1:])
                        all_t.append(ids[0, PREFILL_LEN + 1 :])
                causal_results[gname][str(bits)][sname] = {
                    "aggregate": distribution_metrics(torch.cat(all_r), torch.cat(all_q), torch.cat(all_t))
                }

    # Also run full-sequence 2-bit and 4-bit (g64) for direct comparison with Qwen2.5-0.5B
    for bits in [2, 4]:
        full_seq_g64_results[str(bits)] = {}
        for sname, (k_mode, v_mode) in MODEL_STRATEGIES.items():
            all_r, all_q, all_t = [], [], []
            with torch.no_grad(), patched_llama_eager_kv_quant(bits, k_mode, v_mode, 64):
                for pname, ids in prompt_inputs.items():
                    out = model(input_ids=ids, use_cache=False)
                    all_q.append(out.logits[0, :-1])
                    all_r.append(ref_full_logits[pname])
                    all_t.append(ids[0, 1:])
            full_seq_g64_results[str(bits)][sname] = {
                "aggregate": distribution_metrics(torch.cat(all_r), torch.cat(all_q), torch.cat(all_t))
            }

    payload = {
        "model_id": MODEL_ID,
        "dtype": "float32",
        "device": "cpu",
        "seed": SEED,
        "seq_len": SEQ_LEN,
        "prefill_len": PREFILL_LEN,
        "architecture": {
            "num_layers": num_layers,
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "gqa_groups": num_q_heads // num_kv_heads,
            "head_dim": head_dim,
            "hidden_size": cfg.hidden_size,
            "attention_bias": bool(getattr(cfg, "attention_bias", False)),
            "rope_theta": float(cfg.rope_theta),
            "bos_token_id": cfg.bos_token_id,
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "exp_a": exp_a_prompts,
        "exp_bc_layer": layer_results,
        "sink_paradox": sink_paradox,
        "exp_c_causal_prefill": causal_results,
        "exp_c_full_seq_g64": full_seq_g64_results,
    }
    out_path = OUT_DIR / "tinyllama_cross_arch_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved all TinyLlama cross-architecture metrics -> {out_path} ({payload['elapsed_sec']}s)")

    # Print crisp summary
    sa = exp_a_prompts["science_prose"]["summary"]
    print("\n=== TINYLLAMA EXP A SUMMARY (science_prose, 22L x 4KV = 88 heads) ===")
    for tn in ["K", "K_pre", "V"]:
        v = sa[tn]["all_tokens"]
        print(
            f"  {tn:5s}: max={v['max_abs_across_all']:6.2f} | RMS ch={v['mean_per_channel_range_rms']:.2f} "
            f"(G64={v['mean_per_channel_g64_range_rms']:.2f}) vs tok={v['mean_per_token_range_rms']:.2f} | "
            f"ch beats tok: {100*v['frac_heads_ch_beats_tok_rms']:.1f}% (G64: {100*v['frac_heads_ch_g64_beats_tok_rms']:.1f}%) | "
            f"R2(ch)={v['mean_r2_channel']:.3f}, ch_out={v['median_ch_outlier_ratio']:.2f}x | "
            f"sink tok0/rest={sa[tn]['sink']['median_tok0_rms_over_rest']:.2f}x"
        )

    sp = sink_paradox["summary"]
    sp2 = sp["g64"]["2"]
    print("\n=== TINYLLAMA SINK PARADOX (2-bit, G=64) ===")
    print(
        f"  Tok-0 attn mass={100*sp['mean_tok0_attn_mass']:.1f}% (max {100*sp['max_tok0_attn_mass']:.1f}%) | "
        f"||V[0]||/||V[1:]||={sp['mean_tok0_v_norm']/sp['mean_rest_v_norm']:.2f}x"
    )
    print(
        f"  v_tok_only: E_V={sp2['E_V_tok']:.4f}, E_H={sp2['E_H_tok']:.4f} (protect0={sp2['E_H_tok_protect0']:.4f}), tok0_share={100*sp2['tok0_err_share_tok']:.1f}%"
    )
    print(
        f"  v_ch_only : E_V={sp2['E_V_ch']:.4f}, E_H={sp2['E_H_ch']:.4f} (protect0={sp2['E_H_ch_protect0']:.4f}), tok0_share={100*sp2['tok0_err_share_ch']:.1f}%"
    )

    print("\n=== TINYLLAMA LAYER-LEVEL E_H (G=64, 2-bit / 4-bit) ===")
    for sname in ["k_ch_v_tok", "k_tok_v_tok", "k_ch_v_ch", "k_tok_v_ch"]:
        s2 = layer_results["g64"]["2"][sname]["summary"]
        s4 = layer_results["g64"]["4"][sname]["summary"]
        print(f"  {sname:<12s} | 2-bit: E_K={s2['E_K_mean']:.3f}, E_V={s2['E_V_mean']:.3f}, E_A={s2['E_A_mean']:.3f}, E_H={s2['E_H_mean']:.3f} | 4-bit: E_H={s4['E_H_mean']:.3f}")

    print("\n=== TINYLLAMA MODEL-LEVEL CAUSAL PREFILL (G=64) ===")
    for bits in ["2", "4", "8"]:
        print(f"  --- {bits}-bit ---")
        for sname in ["baseline", "k_ch_v_tok", "k_tok_v_tok", "k_ch_v_ch", "k_tok_v_ch"]:
            a = causal_results["g64"][bits][sname]["aggregate"]
            print(f"    {sname:<12s} | PPL={a['ppl']:8.2f} | KL={a['kl_mean']:7.4f} | Top1={100*a['top1_agree']:5.1f}%")

    print("\n=== TINYLLAMA MODEL-LEVEL FULL-SEQ (G=64) ===")
    for bits in ["2", "4"]:
        print(f"  --- {bits}-bit ---")
        for sname in ["baseline", "k_ch_v_tok", "k_tok_v_tok", "k_ch_v_ch", "k_tok_v_ch"]:
            a = full_seq_g64_results[bits][sname]["aggregate"]
            print(f"    {sname:<12s} | PPL={a['ppl']:8.2f} | KL={a['kl_mean']:7.4f} | Top1={100*a['top1_agree']:5.1f}%")


if __name__ == "__main__":
    main()
