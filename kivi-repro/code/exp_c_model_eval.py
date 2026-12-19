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
from transformers.models.qwen2 import modeling_qwen2

from exp_a_extract_and_analyze import MODEL_ID, PROMPTS, SEED, SEQ_LEN
from quantize import fake_quantize_kv

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs" / "exp_bc"

BITS_LIST = [2, 4, 8]
GROUP_MODES = {
    "full_axis": None,
    "g64": 64,
}
STRATEGIES = {
    "baseline": ("none", "none"),
    "k_ch_v_tok": ("per_channel", "per_token"),
    "k_tok_v_tok": ("per_token", "per_token"),
    "k_ch_v_ch": ("per_channel", "per_channel"),
    "k_tok_v_ch": ("per_token", "per_channel"),
}
PREFILL_LEN = 192

_ORIG_EAGER_ATTN = modeling_qwen2.eager_attention_forward


@contextmanager
def patched_eager_kv_quant(bits, k_mode: str, v_mode: str, group_size):
    def wrapped(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        k_q = fake_quantize_kv(key, bits=bits, mode=k_mode, group_size=group_size)
        v_q = fake_quantize_kv(value, bits=bits, mode=v_mode, group_size=group_size)
        return _ORIG_EAGER_ATTN(
            module, query, k_q, v_q, attention_mask, scaling=scaling, dropout=dropout, **kwargs
        )

    modeling_qwen2.eager_attention_forward = wrapped
    try:
        yield
    finally:
        modeling_qwen2.eager_attention_forward = _ORIG_EAGER_ATTN


def distribution_metrics(ref_logits: torch.Tensor, q_logits: torch.Tensor, target_ids: torch.Tensor) -> dict:
    # ref_logits, q_logits: (N, V), target_ids: (N,)
    log_p = F.log_softmax(ref_logits, dim=-1)
    log_q = F.log_softmax(q_logits, dim=-1)
    p = log_p.exp()
    q = log_q.exp()

    kl = (p * (log_p - log_q)).sum(dim=-1)
    m = 0.5 * (p + q).clamp(min=1e-12)
    jsd = 0.5 * (p * (log_p - m.log())).sum(dim=-1) + 0.5 * (q * (log_q - m.log())).sum(dim=-1)
    tv = 0.5 * (p - q).abs().sum(dim=-1)

    ref_top1 = ref_logits.argmax(dim=-1)
    q_top1 = q_logits.argmax(dim=-1)
    top1_agree = (ref_top1 == q_top1).float()

    ref_top5 = ref_logits.topk(5, dim=-1).indices
    q_top5 = q_logits.topk(5, dim=-1).indices
    top5_hits = (ref_top5.unsqueeze(-1) == q_top5.unsqueeze(-2)).any(dim=-1).float().mean(dim=-1)

    nll = F.cross_entropy(q_logits, target_ids, reduction="none")
    ref_nll = F.cross_entropy(ref_logits, target_ids, reduction="none")

    return {
        "n_positions": int(target_ids.numel()),
        "ppl": float(math.exp(min(float(nll.mean().item()), 50.0))),
        "ref_ppl": float(math.exp(min(float(ref_nll.mean().item()), 50.0))),
        "mean_nll": float(nll.mean().item()),
        "delta_nll": float((nll.mean() - ref_nll.mean()).item()),
        "kl_mean": float(kl.mean().item()),
        "kl_median": float(kl.median().item()),
        "jsd_mean": float(jsd.mean().item()),
        "tv_mean": float(tv.mean().item()),
        "top1_agree": float(top1_agree.mean().item()),
        "top5_overlap": float(top5_hits.mean().item()),
    }


def quantize_dynamic_cache(cache: DynamicCache, bits, k_mode: str, v_mode: str, group_size) -> DynamicCache:
    legacy = cache.to_legacy_cache()
    q_legacy = []
    for k, v in legacy:
        k_q = fake_quantize_kv(k, bits=bits, mode=k_mode, group_size=group_size)
        v_q = fake_quantize_kv(v, bits=bits, mode=v_mode, group_size=group_size)
        q_legacy.append((k_q, v_q))
    return DynamicCache.from_legacy_cache(tuple(q_legacy))


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {MODEL_ID} (FP32, CPU) for model-level Experiment C...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()

    prompt_inputs = {}
    for pname, ptext in PROMPTS.items():
        enc = tokenizer(ptext, return_tensors="pt", truncation=True, max_length=SEQ_LEN)
        prompt_inputs[pname] = enc["input_ids"]

    # Reference FP32 forward passes (eager) + prefill caches
    ref_full_logits = {}
    ref_cont_logits = {}
    prefill_caches = {}
    with torch.no_grad():
        for pname, ids in prompt_inputs.items():
            out_full = model(input_ids=ids, use_cache=False)
            ref_full_logits[pname] = out_full.logits[0, :-1].detach().clone()

            out_pre = model(input_ids=ids[:, :PREFILL_LEN], use_cache=True)
            prefill_caches[pname] = out_pre.past_key_values
            cache_copy = quantize_dynamic_cache(out_pre.past_key_values, None, "none", "none", None)
            out_cont = model(input_ids=ids[:, PREFILL_LEN:], past_key_values=cache_copy, use_cache=True)
            # Predict ids[PREFILL_LEN .. SEQ_LEN-1] using logits from [last prefill token, cont[:-1]]
            cont_logits = torch.cat([out_pre.logits[0, -1:], out_cont.logits[0, :-1]], dim=0)
            ref_cont_logits[pname] = cont_logits.detach().clone()

            # Verify split prefill+cont equals full pass exactly
            split_err = float((cont_logits - ref_full_logits[pname][PREFILL_LEN - 1 :]).abs().max().item())
            assert split_err < 1e-4, f"Prefill+cont mismatch for {pname}: {split_err}"
    print(f"Reference FP32 logits & prefill caches verified across {len(prompt_inputs)} prompts.")

    # Verify patched eager baseline matches original eager exactly
    with torch.no_grad(), patched_eager_kv_quant(None, "none", "none", None):
        out_check = model(input_ids=prompt_inputs["science_prose"], use_cache=False)
        hook_err = float((out_check.logits[0, :-1] - ref_full_logits["science_prose"]).abs().max().item())
        assert hook_err == 0.0, f"Baseline hook mismatch: {hook_err}"
    print(f"Verified patched eager baseline exact match: max_abs_err={hook_err:.2e}")

    full_seq_results = {}
    causal_prefill_results = {}

    for gname, gsize in GROUP_MODES.items():
        full_seq_results[gname] = {}
        causal_prefill_results[gname] = {}
        for bits in BITS_LIST:
            full_seq_results[gname][str(bits)] = {}
            causal_prefill_results[gname][str(bits)] = {}
            for sname, (k_mode, v_mode) in STRATEGIES.items():
                # 1) Full-sequence quantized attention across all 24 layers
                all_ref, all_q, all_tgt = [], [], []
                per_prompt_full = {}
                with torch.no_grad(), patched_eager_kv_quant(bits, k_mode, v_mode, gsize):
                    for pname, ids in prompt_inputs.items():
                        out = model(input_ids=ids, use_cache=False)
                        ql = out.logits[0, :-1]
                        rl = ref_full_logits[pname]
                        tgt = ids[0, 1:]
                        per_prompt_full[pname] = distribution_metrics(rl, ql, tgt)
                        all_ref.append(rl)
                        all_q.append(ql)
                        all_tgt.append(tgt)
                agg_full = distribution_metrics(
                    torch.cat(all_ref, dim=0),
                    torch.cat(all_q, dim=0),
                    torch.cat(all_tgt, dim=0),
                )
                full_seq_results[gname][str(bits)][sname] = {
                    "aggregate": agg_full,
                    "per_prompt": per_prompt_full,
                }

                # 2) Strictly causal prefill-cache quantization (192-tok quantized prefix -> 64-tok continuation)
                all_ref_c, all_q_c, all_tgt_c = [], [], []
                per_prompt_cont = {}
                with torch.no_grad():
                    for pname, ids in prompt_inputs.items():
                        q_cache = quantize_dynamic_cache(
                            prefill_caches[pname], bits=bits, k_mode=k_mode, v_mode=v_mode, group_size=gsize
                        )
                        out_c = model(input_ids=ids[:, PREFILL_LEN:], past_key_values=q_cache, use_cache=True)
                        ql_c = out_c.logits[0, :-1]
                        rl_c = ref_cont_logits[pname][1:]
                        tgt_c = ids[0, PREFILL_LEN + 1 :]
                        per_prompt_cont[pname] = distribution_metrics(rl_c, ql_c, tgt_c)
                        all_ref_c.append(rl_c)
                        all_q_c.append(ql_c)
                        all_tgt_c.append(tgt_c)
                agg_cont = distribution_metrics(
                    torch.cat(all_ref_c, dim=0),
                    torch.cat(all_q_c, dim=0),
                    torch.cat(all_tgt_c, dim=0),
                )
                causal_prefill_results[gname][str(bits)][sname] = {
                    "aggregate": agg_cont,
                    "per_prompt": per_prompt_cont,
                }

    out_path = OUT_DIR / "exp_c_model_metrics.json"
    payload = {
        "model_id": MODEL_ID,
        "dtype": "float32",
        "device": "cpu",
        "seed": SEED,
        "seq_len": SEQ_LEN,
        "prefill_len": PREFILL_LEN,
        "prompts": list(PROMPTS.keys()),
        "bits_list": BITS_LIST,
        "group_modes": GROUP_MODES,
        "strategies": STRATEGIES,
        "elapsed_sec": round(time.time() - t0, 2),
        "full_seq": full_seq_results,
        "causal_prefill": causal_prefill_results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved model-level metrics -> {out_path} ({payload['elapsed_sec']}s)")

    order = ["baseline", "k_ch_v_tok", "k_tok_v_tok", "k_ch_v_ch", "k_tok_v_ch"]
    for eval_name, res_dict in [("FULL-SEQ ALL-24-LAYER QUANT (765 tok)", full_seq_results), ("STRICTLY CAUSAL PREFILL CACHE (192->63 tok x3)", causal_prefill_results)]:
        for gname in ["full_axis", "g64"]:
            print(f"\n================ {eval_name} | {gname} ================")
            for bits in BITS_LIST:
                print(f"\n--- {bits}-bit ---")
                print(f"{'Strategy':<14} | {'PPL':>10} {'dNLL':>7} | {'KL_mean':>8} {'JSD':>7} {'TV':>7} | {'Top1%':>6} {'Top5%':>6}")
                for sname in order:
                    a = res_dict[gname][str(bits)][sname]["aggregate"]
                    print(
                        f"{sname:<14} | {a['ppl']:10.2f} {a['delta_nll']:7.3f} | "
                        f"{a['kl_mean']:8.4f} {a['jsd_mean']:7.4f} {a['tv_mean']:7.4f} | "
                        f"{100*a['top1_agree']:6.1f} {100*a['top5_overlap']:6.1f}"
                    )


if __name__ == "__main__":
    main()
