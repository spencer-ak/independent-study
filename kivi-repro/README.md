# KIVI Reproduction — Presentation Handoff Package

This folder is a self-contained technical bundle documenting our reproduction and mathematical analysis of **KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache** (Liu et al., ICML 2024, arXiv:2402.02750).

## Contents

* **`KIVI_REPRODUCTION_TECHNICAL_REPORT.md`** — Complete 9-section technical report tailored for a mathematics faculty audience and ready for direct use in slide and speaker-script generation.
* **`figures/`** — All 8 visually verified publication-ready figures (300 DPI PNG + vector PDF with Type 42 fonts) plus `figures_manifest.json`:
  * `fig_a1_kv_heatmaps_repro.{png,pdf}` — Qwen2.5-0.5B KIVI Fig. 2 heatmap reproduction (`L0, L7, L14, L22`).
  * `fig_a2_all_layers_geometry.{png,pdf}` — All 24 layers / 48 KV heads summary (range ratio, $R^2_{\text{ch}}$, outlier ratio).
  * `fig_a3_marginal_deep_dive_l14.{png,pdf}` — Layer 14 Head 0 heatmaps with marginal channel & token quantization ranges.
  * `fig_bc1_error_cascade.{png,pdf}` — Layer-level $E_K, E_V, E_A, E_H$ across 2, 4, and 8 bits ($G=64$).
  * `fig_bc2_matrix_vs_attention_paradox.{png,pdf}` — Matrix vs. attention error reversal ($E_V$ vs. $E_H$), token-0 sink mechanism, and K-only vs. V-only ablations.
  * `fig_bc3_model_level_eval.{png,pdf}` — All-24-layer Qwen2.5-0.5B causal prefill PPL, next-token KL, and Top-1 agreement.
  * `fig_e1_cross_arch_comparison.{png,pdf}` — Cross-architecture verification (`Qwen2.5-0.5B` vs. `TinyLlama-1.1B` vs. KIVI Table 1).
  * `fig_e2_tinyllama_heatmaps.{png,pdf}` — TinyLlama-1.1B KIVI Fig. 2 heatmap reproduction (`L0, L7, L14, L21`).
* **`data/`** — All raw JSON experimental outputs and 7 clean CSV summary tables (`table_exp_*.csv`).
* **`code/`** — Complete Python implementation, 5 passing unit tests (`test_quantize.py`), plotting scripts, and `requirements_pinned.txt`.

## Reproducing From Scratch

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r code/requirements_pinned.txt
PYTHONPATH=code .venv/bin/python code/test_quantize.py
PYTHONPATH=code .venv/bin/python code/exp_a_extract_and_analyze.py
PYTHONPATH=code .venv/bin/python code/exp_bc_layer_eval.py
PYTHONPATH=code .venv/bin/python code/exp_c_sink_paradox.py
PYTHONPATH=code .venv/bin/python code/exp_c_model_eval.py
PYTHONPATH=code .venv/bin/python code/exp_d_generation_demo.py
PYTHONPATH=code .venv/bin/python code/exp_e_tinyllama_cross_arch.py
```
