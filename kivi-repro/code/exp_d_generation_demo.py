import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from exp_a_extract_and_analyze import MODEL_ID, PROMPTS, SEED
from quantize import fake_quantize_kv

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs" / "exp_d"

MAX_NEW_TOKENS = 48
STRATEGIES = [
    ("baseline", "none", "none"),
    ("k_ch_v_tok", "per_channel", "per_token"),
    ("k_ch_v_ch", "per_channel", "per_channel"),
    ("k_tok_v_tok", "per_token", "per_token"),
    ("k_tok_v_ch", "per_token", "per_channel"),
]

DEMO_PROMPTS = {
    "coqa_harbor": (
        "Read the passage carefully and answer the question using only facts from the passage.\n\n"
        "Passage:\n"
        + PROMPTS["narrative_prose"]
        + "\n\n"
        "Question: What was the harbor master's name?\n"
        "Answer: Henrik.\n\n"
        "Question: What three items did Clara carry in her canvas satchel, and where was she delivering the water samples?\n"
        "Answer:"
    ),
    "coqa_astronomy": (
        "Read the passage carefully and answer the question using only facts from the passage.\n\n"
        "Passage:\n"
        + PROMPTS["history_prose"]
        + "\n\n"
        "Question: Where was Tycho Brahe's island observatory located?\n"
        "Answer: Uraniborg.\n\n"
        "Question: What work did Galileo publish in 1610, and what did Isaac Newton publish in 1687?\n"
        "Answer:"
    ),
}


def quantize_cache(cache: DynamicCache, bits, k_mode: str, v_mode: str, group_size) -> DynamicCache:
    legacy = cache.to_legacy_cache()
    q_legacy = [
        (
            fake_quantize_kv(k, bits=bits, mode=k_mode, group_size=group_size),
            fake_quantize_kv(v, bits=bits, mode=v_mode, group_size=group_size),
        )
        for k, v in legacy
    ]
    return DynamicCache.from_legacy_cache(tuple(q_legacy))


def greedy_generate_from_cache(model, tokenizer, first_logits: torch.Tensor, cache: DynamicCache, max_new: int):
    # Note: first_logits came from exact FP32 prefill; to make EVERY generated token depend on the
    # quantized KV cache, we pass the final prompt token through the quantized prefix cache instead.
    generated = []
    next_id = int(first_logits.argmax(dim=-1).item())
    generated.append(next_id)
    cur_cache = cache
    eos_id = tokenizer.eos_token_id
    with torch.no_grad():
        for _ in range(max_new - 1):
            inp = torch.tensor([[next_id]], dtype=torch.long)
            out = model(input_ids=inp, past_key_values=cur_cache, use_cache=True)
            cur_cache = out.past_key_values
            next_id = int(out.logits[0, -1].argmax(dim=-1).item())
            generated.append(next_id)
            if eos_id is not None and next_id == eos_id:
                break
    return generated, tokenizer.decode(generated, skip_special_tokens=True)


def run_demo_for_prompt(model, tokenizer, prompt_text: str, group_size: int = 64):
    ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"]
    prefix_ids = ids[:, :-1]
    last_tok = ids[:, -1:]
    with torch.no_grad():
        pre_out = model(input_ids=prefix_ids, use_cache=True)
        prefix_cache = pre_out.past_key_values

    results = {"prompt_tokens": int(ids.shape[1]), "prefix_cache_tokens": int(prefix_ids.shape[1]), "runs": {}}
    ref_ids = None

    for bits in [2, 4]:
        results["runs"][str(bits)] = {}
        for sname, k_mode, v_mode in STRATEGIES:
            if bits == 4 and sname == "baseline":
                results["runs"]["4"]["baseline"] = results["runs"]["2"]["baseline"]
                continue
            q_cache = quantize_cache(prefix_cache, bits=bits, k_mode=k_mode, v_mode=v_mode, group_size=group_size)
            with torch.no_grad():
                step0 = model(input_ids=last_tok, past_key_values=q_cache, use_cache=True)
            gen_ids, gen_text = greedy_generate_from_cache(
                model, tokenizer, step0.logits[0, -1], step0.past_key_values, MAX_NEW_TOKENS
            )
            if sname == "baseline" and ref_ids is None:
                ref_ids = gen_ids
            # Exact prefix match length and token overlap vs FP32 baseline
            prefix_match = 0
            for a, b in zip(ref_ids, gen_ids):
                if a == b:
                    prefix_match += 1
                else:
                    break
            pos_agree = sum(a == b for a, b in zip(ref_ids, gen_ids)) / max(len(ref_ids), 1)
            results["runs"][str(bits)][sname] = {
                "generated_text": gen_text,
                "generated_tokens": len(gen_ids),
                "exact_prefix_match_tokens": prefix_match,
                "position_agreement_vs_fp32": round(pos_agree, 4),
            }
    return results


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {MODEL_ID} (FP32, eager, CPU) for side-by-side generation demo...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32, attn_implementation="eager")
    model.eval()

    all_demos = {}
    for pname, ptext in DEMO_PROMPTS.items():
        all_demos[pname] = run_demo_for_prompt(model, tokenizer, ptext, group_size=64)

    out_path = OUT_DIR / "generation_demo_qwen25_05b.json"
    payload = {
        "model_id": MODEL_ID,
        "dtype": "float32",
        "group_size": 64,
        "max_new_tokens": MAX_NEW_TOKENS,
        "decoding": "greedy (do_sample=False)",
        "method": "Prefill prompt[:-1] in FP32 -> fake-quantize prefix KV cache across all 24 layers -> run final prompt token and 48 greedy decode steps against quantized prefix cache",
        "elapsed_sec": round(time.time() - t0, 2),
        "demos": all_demos,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved generation demo -> {out_path} ({payload['elapsed_sec']}s)")

    for pname, res in all_demos.items():
        print(f"\n==================== {pname} (prefix={res['prefix_cache_tokens']} tok, G=64) ====================")
        for bits in ["2", "4"]:
            print(f"\n--- {bits}-bit ---")
            for sname, _, _ in STRATEGIES:
                r = res["runs"][bits][sname]
                txt = r["generated_text"].replace("\n", "\\n")
                print(f"  {sname:<12s} [match={r['exact_prefix_match_tokens']:2d}/{len(res['runs']['2']['baseline']['generated_text']) and r['generated_tokens']:2d}, pos={100*r['position_agreement_vs_fp32']:5.1f}%]: {txt}")


if __name__ == "__main__":
    main()
