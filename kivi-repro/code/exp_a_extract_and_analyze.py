import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

MODEL_ID = "Qwen/Qwen2.5-0.5B"
SEQ_LEN = 256
GROUP_SIZE = 64
SEED = 20261210
OUT_DIR = Path(__file__).resolve().parent / "outputs" / "exp_a"

PROMPTS = {
    "science_prose": (
        "In numerical linear algebra, the singular value decomposition factors any real or complex "
        "matrix into an orthogonal basis for the column space, a diagonal matrix of non-negative "
        "singular values, and an orthogonal basis for the row space. This factorization reveals "
        "the intrinsic rank of a linear transformation and provides the optimal low-rank "
        "approximation in both the Frobenius norm and the spectral norm, a result established by "
        "the Eckart-Young-Mirsky theorem. When large matrices arise in scientific computing or "
        "machine learning, storing every entry at full floating-point precision quickly becomes "
        "a memory bandwidth bottleneck rather than a compute bottleneck. Modern transformer "
        "language models encounter a closely related constraint during autoregressive generation. "
        "As the model produces each new token, self-attention must compare the current query "
        "vector against every previously computed key vector and then form a weighted sum of "
        "every previously computed value vector. Rather than recomputing those projections at "
        "every step, inference engines cache the past keys and values across all layers and "
        "attention heads. As context lengths grow into the tens of thousands of tokens, the "
        "key-value cache dominates GPU memory consumption and limits batch size. Compressing "
        "these cached tensors via low-bit quantization can drastically reduce memory traffic, "
        "provided the quantization scheme respects the empirical geometry of the hidden "
        "representations. Specifically, if a handful of coordinate axes consistently carry "
        "magnitudes an order of magnitude larger than the remaining coordinates across all "
        "sequence positions, sharing a single quantization scale across coordinates forces "
        "every ordinary feature into a coarse rounding grid. Grouping numbers along the axis "
        "with smaller internal dynamic range preserves fidelity without increasing bit width. "
        "Understanding how these structured outliers interact with rotary positional embeddings, "
        "scaled dot products, and the exponential sensitivity of softmax connects classical "
        "matrix perturbation theory directly to practical systems engineering for large language "
        "models."
    ),
    "narrative_prose": (
        "Clara arrived at the harbor just before dawn, when the wooden planks of the pier were "
        "still slick with salt mist and the fishing boats rocked gently against their moorings. "
        "She carried a canvas satchel containing her grandfather's brass compass, two folded "
        "nautical charts, and a leather notebook filled with tide tables he had copied by hand "
        "forty winters earlier. The harbor master, an older man named Henrik who rarely spoke "
        "more than ten words before sunrise, was already coiling heavy rope near the fuel dock. "
        "He looked up as her footsteps echoed across the boards and nodded toward the narrow "
        "channel where the fog was beginning to lift in pale ribbons. According to the coastal "
        "radio forecast, a brisk wind from the northwest would arrive by midday, pushing choppy "
        "swells past the outer lighthouse and making the return crossing far slower than the "
        "outbound run. Clara checked the fuel gauge on the small wooden launch, stowed her "
        "satchel beneath the dry bench, and untied the bow line with practiced ease. She had "
        "promised the marine biologist on Cedar Island that the water samples and temperature "
        "loggers would reach the mainland laboratory before the afternoon ferry departed. As the "
        "outboard engine coughed once and settled into a steady hum, gulls lifted from the "
        "pilings and wheeled overhead in wide, unhurried circles. Steering past the red channel "
        "marker, she watched the town's windows catch the first amber light from the eastern "
        "hills while the open bay stretched ahead like hammered pewter. Every headland along the "
        "sound carried a story from her childhood summers, from the collapsed stone breakwater "
        "where they had dug for clams to the narrow cove sheltered by twisted spruce trees. "
        "Halfway across the strait, a pod of harbor porpoises surfaced briefly off the port bow, "
        "their dark backs curving smoothly through the cold gray water before vanishing again "
        "into the current without leaving more than a ring of faint ripples behind them."
    ),
    "history_prose": (
        "During the seventeenth century, European astronomy underwent a decisive transformation "
        "driven equally by improved optical instruments and by systematic mathematical analysis "
        "of planetary observations. For decades prior to the invention of the telescope, Tycho "
        "Brahe had compiled naked-eye measurements of planetary positions from his island "
        "observatory of Uraniborg with an angular precision rarely exceeding two arcminutes. "
        "When Johannes Kepler inherited those ledgers in Prague, he spent years testing circular "
        "epicyclic models against the orbit of Mars before concluding that a small eight-minute "
        "discrepancy could not be dismissed as observational error. Abandoning uniform circular "
        "motion led Kepler to formulate the elliptical law of planetary orbits and the equal-area "
        "law linking orbital speed to heliocentric distance. Around the same time, Galileo "
        "Galilei refined Dutch spyglass designs into astronomical telescopes capable of resolving "
        "lunar craters, the phases of Venus, and four satellites orbiting Jupiter. Published in "
        "Sidereus Nuncius in 1610, these observations challenged the traditional Aristotelian "
        "distinction between terrestrial and celestial matter. Over the subsequent half century, "
        "Christiaan Huygens and Giovanni Domenico Cassini extended telescopic optics to study "
        "Saturn's rings, measure the rotation periods of planets, and refine estimates of the "
        "astronomical unit through coordinated observations of Mars from Paris and Cayenne. "
        "This accumulation of accurate kinematic laws and empirical constants prepared the "
        "ground for Isaac Newton's Principia Mathematica in 1687, which unified terrestrial "
        "mechanics and celestial motion under the inverse-square law of universal gravitation. "
        "The resulting framework turned astronomy from a primarily descriptive catalog of angular "
        "positions into a predictive dynamical science able to compute perturbations, tidal "
        "forces, and the return of periodic comets with remarkable quantitative fidelity across "
        "generations of subsequent observations."
    ),
}


def compute_matrix_stats(x: np.ndarray, group_size: int = GROUP_SIZE) -> dict:
    abs_x = np.abs(x)
    t_len, d_dim = x.shape

    ch_range = x.max(axis=0) - x.min(axis=0)
    tok_range = x.max(axis=1) - x.min(axis=1)

    ch_range_mean = float(ch_range.mean())
    tok_range_mean = float(tok_range.mean())
    ch_range_rms = float(np.sqrt(np.mean(ch_range ** 2)))
    tok_range_rms = float(np.sqrt(np.mean(tok_range ** 2)))

    n_groups = t_len // group_size
    if n_groups > 0:
        x_g = x[: n_groups * group_size].reshape(n_groups, group_size, d_dim)
        g_ch_range = x_g.max(axis=1) - x_g.min(axis=1)
        ch_g_range_mean = float(g_ch_range.mean())
        ch_g_range_rms = float(np.sqrt(np.mean(g_ch_range ** 2)))
    else:
        ch_g_range_mean = ch_range_mean
        ch_g_range_rms = ch_range_rms

    ch_mean_abs = abs_x.mean(axis=0)
    tok_mean_abs = abs_x.mean(axis=1)
    ch_max_abs = abs_x.max(axis=0)

    eps = 1e-12
    total_var = float(np.var(abs_x))
    r2_channel = float(np.var(ch_mean_abs) / (total_var + eps))
    r2_token = float(np.var(tok_mean_abs) / (total_var + eps))

    top3_idx = np.argsort(ch_mean_abs)[::-1][:3]

    return {
        "shape": [int(t_len), int(d_dim)],
        "abs_mean": float(abs_x.mean()),
        "abs_median": float(np.median(abs_x)),
        "abs_p95": float(np.percentile(abs_x, 95)),
        "abs_p99": float(np.percentile(abs_x, 99)),
        "abs_max": float(abs_x.max()),
        "rms": float(np.sqrt(np.mean(x ** 2))),
        "per_channel_range_mean": ch_range_mean,
        "per_token_range_mean": tok_range_mean,
        "per_channel_range_rms": ch_range_rms,
        "per_token_range_rms": tok_range_rms,
        "per_channel_g64_range_mean": ch_g_range_mean,
        "per_channel_g64_range_rms": ch_g_range_rms,
        "range_ratio_tok_over_ch": float(tok_range_mean / (ch_range_mean + eps)),
        "rms_range_ratio_tok_over_ch": float(tok_range_rms / (ch_range_rms + eps)),
        "rms_range_ratio_tok_over_ch_g64": float(tok_range_rms / (ch_g_range_rms + eps)),
        "ch_mean_abs_max_over_median": float(ch_mean_abs.max() / (np.median(ch_mean_abs) + eps)),
        "tok_mean_abs_max_over_median": float(tok_mean_abs.max() / (np.median(tok_mean_abs) + eps)),
        "ch_max_abs_max_over_median": float(ch_max_abs.max() / (np.median(ch_max_abs) + eps)),
        "r2_channel": r2_channel,
        "r2_token": r2_token,
        "top3_channels": [int(i) for i in top3_idx],
        "top3_channel_mean_abs": [float(ch_mean_abs[i]) for i in top3_idx],
    }


def compute_sink_stats(x: np.ndarray) -> dict:
    eps = 1e-12
    tok0 = x[0]
    rest = x[1:]
    tok0_rms = float(np.sqrt(np.mean(tok0 ** 2)))
    rest_rms_per_tok = np.sqrt(np.mean(rest ** 2, axis=1))
    rest_median_rms = float(np.median(rest_rms_per_tok))
    tok0_max = float(np.max(np.abs(tok0)))
    rest_max = float(np.max(np.abs(rest)))
    return {
        "tok0_rms": tok0_rms,
        "rest_median_rms": rest_median_rms,
        "tok0_rms_over_rest_median": float(tok0_rms / (rest_median_rms + eps)),
        "tok0_max_abs": tok0_max,
        "rest_max_abs": rest_max,
        "tok0_max_over_rest_max": float(tok0_max / (rest_max + eps)),
    }


def run_prompt_extraction(model, tokenizer, prompt_text: str, seq_len: int):
    enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=seq_len)
    input_ids = enc["input_ids"]
    actual_len = int(input_ids.shape[1])
    if actual_len < seq_len:
        raise ValueError(f"Prompt tokenized to {actual_len} < {seq_len} tokens")
    tokens = [tokenizer.decode([tid]) for tid in input_ids[0].tolist()]

    num_layers = model.config.num_hidden_layers
    num_q_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // num_q_heads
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

    causal_mask = torch.full((actual_len, actual_len), float("-inf"), dtype=torch.float32)
    causal_mask = torch.triu(causal_mask, diagonal=1)

    verification = []
    for layer_idx in range(num_layers):
        cache_k = legacy_cache[layer_idx][0][0].detach().cpu()
        cache_v = legacy_cache[layer_idx][1][0].detach().cpu()
        q = captured[layer_idx]["Q"]
        k = captured[layer_idx]["K"]
        v = captured[layer_idx]["V"]
        h_hf = captured[layer_idx]["H_hf"]

        cache_k_err = float((k - cache_k).abs().max().item())
        cache_v_err = float((v - cache_v).abs().max().item())

        k_rep = repeat_kv(k.unsqueeze(0), num_kv_groups)[0]
        v_rep = repeat_kv(v.unsqueeze(0), num_kv_groups)[0]
        scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scaling + causal_mask.unsqueeze(0)
        attn_probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        h_manual = torch.matmul(attn_probs, v_rep)

        diff = h_manual - h_hf
        max_abs_err = float(diff.abs().max().item())
        rel_frob_err = float(torch.linalg.norm(diff) / (torch.linalg.norm(h_hf) + 1e-12))

        verification.append({
            "layer": layer_idx,
            "cache_k_max_abs_err": cache_k_err,
            "cache_v_max_abs_err": cache_v_err,
            "attn_h_max_abs_err": max_abs_err,
            "attn_h_rel_frob_err": rel_frob_err,
        })
        assert cache_k_err < 1e-6, f"Layer {layer_idx} cache K mismatch: {cache_k_err}"
        assert cache_v_err < 1e-6, f"Layer {layer_idx} cache V mismatch: {cache_v_err}"
        assert max_abs_err < 1e-4, f"Layer {layer_idx} manual attention mismatch: {max_abs_err}"

    return captured, verification, input_ids[0].tolist(), tokens


def analyze_captured(captured: dict, num_layers: int, num_kv_heads: int) -> list:
    records = []
    for layer_idx in range(num_layers):
        k_np = captured[layer_idx]["K"].numpy()
        k_pre_np = captured[layer_idx]["K_pre"].numpy()
        v_np = captured[layer_idx]["V"].numpy()
        for head_idx in range(num_kv_heads):
            rec = {"layer": layer_idx, "kv_head": head_idx}
            for name, arr in [("K", k_np[head_idx]), ("K_pre", k_pre_np[head_idx]), ("V", v_np[head_idx])]:
                rec[name] = {
                    "all_tokens": compute_matrix_stats(arr),
                    "excl_token0": compute_matrix_stats(arr[1:]),
                    "sink": compute_sink_stats(arr),
                }
            records.append(rec)
    return records


def summarize_records(records: list) -> dict:
    summary = {}
    for tensor_name in ["K", "K_pre", "V"]:
        summary[tensor_name] = {}
        for view in ["all_tokens", "excl_token0"]:
            vals = [r[tensor_name][view] for r in records]
            summary[tensor_name][view] = {
                "mean_per_channel_range": float(np.mean([v["per_channel_range_mean"] for v in vals])),
                "mean_per_token_range": float(np.mean([v["per_token_range_mean"] for v in vals])),
                "mean_per_channel_range_rms": float(np.mean([v["per_channel_range_rms"] for v in vals])),
                "mean_per_token_range_rms": float(np.mean([v["per_token_range_rms"] for v in vals])),
                "mean_per_channel_g64_range_rms": float(np.mean([v["per_channel_g64_range_rms"] for v in vals])),
                "median_range_ratio_tok_over_ch": float(np.median([v["range_ratio_tok_over_ch"] for v in vals])),
                "median_rms_range_ratio_tok_over_ch": float(np.median([v["rms_range_ratio_tok_over_ch"] for v in vals])),
                "median_rms_range_ratio_tok_over_ch_g64": float(np.median([v["rms_range_ratio_tok_over_ch_g64"] for v in vals])),
                "frac_heads_ch_beats_tok_rms": float(np.mean([v["rms_range_ratio_tok_over_ch"] > 1.0 for v in vals])),
                "frac_heads_ch_g64_beats_tok_rms": float(np.mean([v["rms_range_ratio_tok_over_ch_g64"] > 1.0 for v in vals])),
                "mean_ch_outlier_ratio": float(np.mean([v["ch_mean_abs_max_over_median"] for v in vals])),
                "median_ch_outlier_ratio": float(np.median([v["ch_mean_abs_max_over_median"] for v in vals])),
                "mean_tok_outlier_ratio": float(np.mean([v["tok_mean_abs_max_over_median"] for v in vals])),
                "mean_r2_channel": float(np.mean([v["r2_channel"] for v in vals])),
                "mean_r2_token": float(np.mean([v["r2_token"] for v in vals])),
                "max_abs_across_all": float(np.max([v["abs_max"] for v in vals])),
                "median_p99_abs": float(np.median([v["abs_p99"] for v in vals])),
            }
        sinks = [r[tensor_name]["sink"] for r in records]
        summary[tensor_name]["sink"] = {
            "median_tok0_rms_over_rest": float(np.median([s["tok0_rms_over_rest_median"] for s in sinks])),
            "max_tok0_rms_over_rest": float(np.max([s["tok0_rms_over_rest_median"] for s in sinks])),
            "median_tok0_max_over_rest_max": float(np.median([s["tok0_max_over_rest_max"] for s in sinks])),
        }
    return summary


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
        f"Model loaded: layers={num_layers}, Q_heads={num_q_heads}, "
        f"KV_heads={num_kv_heads}, head_dim={head_dim}, hidden={cfg.hidden_size}"
    )

    all_prompt_results = {}
    primary_tensors = None

    for prompt_name, prompt_text in PROMPTS.items():
        print(f"\nRunning forward pass & verification for prompt='{prompt_name}' (T={SEQ_LEN})...")
        captured, verification, token_ids, tokens = run_prompt_extraction(
            model, tokenizer, prompt_text, SEQ_LEN
        )
        max_h_err = max(v["attn_h_max_abs_err"] for v in verification)
        max_k_err = max(v["cache_k_max_abs_err"] for v in verification)
        max_v_err = max(v["cache_v_max_abs_err"] for v in verification)
        print(
            f"  [PASS] All {num_layers} layers verified: "
            f"max|H_manual - H_hf|={max_h_err:.2e}, cache_K_err={max_k_err:.2e}, cache_V_err={max_v_err:.2e}"
        )

        records = analyze_captured(captured, num_layers, num_kv_heads)
        summary = summarize_records(records)
        all_prompt_results[prompt_name] = {
            "prompt_text": prompt_text,
            "seq_len": len(token_ids),
            "token_ids": token_ids,
            "first_10_tokens": tokens[:10],
            "verification": verification,
            "max_attn_h_abs_err": max_h_err,
            "summary": summary,
            "records": records,
        }

        if prompt_name == "science_prose":
            primary_tensors = {
                "Q": torch.stack([captured[l]["Q"] for l in range(num_layers)], dim=0),
                "K_pre": torch.stack([captured[l]["K_pre"] for l in range(num_layers)], dim=0),
                "K": torch.stack([captured[l]["K"] for l in range(num_layers)], dim=0),
                "V": torch.stack([captured[l]["V"] for l in range(num_layers)], dim=0),
                "H_hf": torch.stack([captured[l]["H_hf"] for l in range(num_layers)], dim=0),
                "token_ids": token_ids,
                "tokens": tokens,
            }

    tensors_path = OUT_DIR / "qkv_science_prose.pt"
    torch.save(primary_tensors, tensors_path)

    metrics_path = OUT_DIR / "exp_a_metrics.json"
    metadata = {
        "model_id": MODEL_ID,
        "dtype": "float32",
        "device": "cpu",
        "attn_implementation": "eager",
        "seed": SEED,
        "seq_len": SEQ_LEN,
        "group_size": GROUP_SIZE,
        "architecture": {
            "num_layers": num_layers,
            "num_q_heads": num_q_heads,
            "num_kv_heads": num_kv_heads,
            "gqa_groups": num_q_heads // num_kv_heads,
            "head_dim": head_dim,
            "hidden_size": cfg.hidden_size,
            "rope_theta": float(getattr(cfg, "rope_theta", 0.0)),
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "prompts": all_prompt_results,
    }
    metrics_path.write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved tensors -> {tensors_path}")
    print(f"Saved metrics -> {metrics_path}")

    print("\n================ EXPERIMENT A SUMMARY (science_prose) ================")
    s = all_prompt_results["science_prose"]["summary"]
    for tname in ["K", "K_pre", "V"]:
        print(f"\nTensor: {tname} | Sink tok0/rest median RMS ratio = {s[tname]['sink']['median_tok0_rms_over_rest']:.2f}x (max {s[tname]['sink']['max_tok0_rms_over_rest']:.2f}x)")
        for view in ["all_tokens", "excl_token0"]:
            v = s[tname][view]
            print(
                f"  [{view:11s}] "
                f"RMS range ch={v['mean_per_channel_range_rms']:.3f} (G64={v['mean_per_channel_g64_range_rms']:.3f}) vs tok={v['mean_per_token_range_rms']:.3f} | "
                f"tok/ch ratio={v['median_rms_range_ratio_tok_over_ch']:.2f}x (G64={v['median_rms_range_ratio_tok_over_ch_g64']:.2f}x) | "
                f"ch beats tok: {100*v['frac_heads_ch_beats_tok_rms']:.1f}% (G64: {100*v['frac_heads_ch_g64_beats_tok_rms']:.1f}%) | "
                f"ch outlier={v['median_ch_outlier_ratio']:.2f}x | "
                f"R2(ch)={v['mean_r2_channel']:.3f} vs R2(tok)={v['mean_r2_token']:.3f}"
            )

    print("\n================ CROSS-PROMPT CONSISTENCY (excl_token0) ================")
    for pname, pdata in all_prompt_results.items():
        ks = pdata["summary"]["K"]["excl_token0"]
        vs = pdata["summary"]["V"]["excl_token0"]
        print(
            f"  {pname:16s} | "
            f"K: tok/ch RMS={ks['median_rms_range_ratio_tok_over_ch']:.2f}x (G64={ks['median_rms_range_ratio_tok_over_ch_g64']:.2f}x), R2(ch)={ks['mean_r2_channel']:.3f}, ch_out={ks['median_ch_outlier_ratio']:.2f}x | "
            f"V: tok/ch RMS={vs['median_rms_range_ratio_tok_over_ch']:.2f}x (G64={vs['median_rms_range_ratio_tok_over_ch_g64']:.2f}x), R2(ch)={vs['mean_r2_channel']:.3f}, ch_out={vs['median_ch_outlier_ratio']:.2f}x"
        )


if __name__ == "__main__":
    main()
