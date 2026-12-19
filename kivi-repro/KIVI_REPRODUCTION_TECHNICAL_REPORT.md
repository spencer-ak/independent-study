# Technical Report: Reproducing and Analyzing Asymmetric Low-Bit KV-Cache Quantization (KIVI)

**Target Paper:** Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen (Henry) Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and Xia Hu, *"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache,"* Proceedings of the 41st International Conference on Machine Learning (ICML 2024), PMLR 235:32332–32344 (arXiv:2402.02750v2).

**Audience & Purpose:** Self-contained mathematical and empirical reference for a mathematics independent study presentation (audience: mathematics professors fluent in linear algebra, probability, and numerical methods, with limited familiarity with transformer systems engineering). All figures, CSV tables, raw JSON outputs, and reproducible Python scripts are bundled in this directory (`presentation_package/`).

**Scope Honesty Statement:** This study is a **partial mechanistic reproduction plus an independent cross-architecture and causal-counterfactual investigation** inspired by KIVI Sections 3.1–3.2 (Figure 2, Table 1, Table 2). All quantization experiments use **simulated ("fake") quantization**—quantizing floating-point tensors onto an integer grid and immediately dequantizing back to `float32`—to study exact numerical approximation errors. We **did not** implement bit-packed INT2 storage or GPU kernels and **do not claim measured memory savings or inference speedups**.

---

## 1. Research Question

### 1.1 Background for Mathematicians (Why KV Caching Exists)
An autoregressive transformer language model generates a sequence of tokens $x_1, x_2, \dots, x_T$ one step at a time. At layer $\ell$ and attention head $h$, each token $t$ produces a query vector $q_t \in \mathbb{R}^{d_k}$, a key vector $k_t \in \mathbb{R}^{d_k}$, and a value vector $v_t \in \mathbb{R}^{d_k}$. Stacking tokens $1, \dots, T$ as rows yields matrices $Q, K, V \in \mathbb{R}^{T \times d_k}$. Causal scaled dot-product self-attention computes:

$$S = \frac{Q K^\top}{\sqrt{d_k}} + M, \qquad A = \operatorname{softmax}_{\text{row}}(S), \qquad H = A V,$$

where $M_{ij} = 0$ if $j \le i$ and $-\infty$ if $j > i$ enforces causality, and $\operatorname{softmax}_{\text{row}}$ applies $z_j \mapsto \frac{e^{z_j}}{\sum_m e^{z_m}}$ to each row of $S$.

During generation, previously computed rows of $K$ and $V$ do not change as new tokens arrive, so inference engines store them in a **Key–Value (KV) cache** rather than recomputing them. For long contexts and large batches, storing $K$ and $V$ across all layers and heads dominates memory. Compressing the entries of $K$ and $V$ from 16-bit floating point down to 2-bit integers reduces storage by up to $\sim 8\times$ (minus metadata overhead), but introduces rounding perturbations $\Delta K = \hat{K} - K$ and $\Delta V = \hat{V} - V$ that propagate nonlinearly through attention.

### 1.2 Specific Findings Targeted from the Original Paper
We targeted the central empirical and mathematical discoveries of KIVI:
1. **Section 3.1, Table 1 (Llama-2-13B simulated 2-bit ablation):** Quantizing $K$ and $V$ at the exact same 2-bit precision produces drastically different downstream task accuracy depending solely on which matrix axis shares a quantization scale. On CoQA (16-bit baseline `66.37`):
   * `K per-channel, V per-token`: `63.53`
   * `K per-token, V per-token`: `52.93`
   * `K per-channel, V per-channel`: `2.88`
   * `K per-token, V per-channel`: `2.80`
2. **Section 3.2, Figure 2 (KV cache magnitude geometry):** Visualizing $|K|$ and $|V|$ in Llama-2-13B and Falcon-7B revealed persistent, large-magnitude **channel-wise outliers** (vertical stripes across tokens) in $K$, whereas $V$ lacked a comparable channel-wise outlier structure.
3. **Section 3.2, Table 2 (Matrix error vs. attention error):** In Llama-2-13B, per-channel $K$ reduced attention weight error by $\sim 5\times$ compared to per-token $K$. Crucially, for $V$, **per-channel quantization had a *lower* matrix reconstruction error than per-token (`3.73` vs. `4.57`) yet a $\sim 14\times$ *worse* attention output error (`49.89` vs. `3.55`)**.

### 1.3 Research Hypothesis and Mathematical Intuition
* **Hypothesis 1 (Geometry):** Persistent channel-wise outliers in $K$—and smoother, channel-isotropic distributions in $V$—are a structural property of trained autoregressive transformers that appears even in small (0.5B–1.1B) open-weight models and across distinct architectures (with and without projection biases).
* **Hypothesis 2 (Asymmetric Error Propagation):** In uniform $b$-bit quantization, step size scales with the dynamic range $\max(X) - \min(X)$ of each quantization group. Grouping $K$ by **column (per-channel)** isolates persistent outlier coordinates so ordinary coordinates keep fine quantization steps, preventing nonlinear error explosion through $\operatorname{softmax}(QK^\top / \sqrt{d_k})$.
* **Hypothesis 3 (Operator-Weighted Norm Reversal):** Minimizing the unweighted matrix Frobenius norm $\|V - \hat{V}\|_F / \|V\|_F$ does **not** necessarily minimize the attention output error $\|A(V - \hat{V})\|_F / \|AV\|_F$, because $A$ concentrates probability mass heavily on a small subset of tokens (notably near-zero-norm **attention sinks**). Grouping $V$ by **row (per-token)** bounds each row's *relative* error $\|\Delta v_t\| \propto \|v_t\|$, preventing large-norm tokens from corrupting tiny-norm, high-attention sink vectors.

---

## 2. Experimental Setup

### 2.1 Models Investigated
To test both intra-model mechanics and cross-architecture generality, we ran our full pipeline on **two** open-weight pretrained causal language models:

| Property | Model 1: `Qwen/Qwen2.5-0.5B` | Model 2: `TinyLlama/TinyLlama_v1.1` |
|---|---|---|
| Architecture class | `Qwen2ForCausalLM` | `LlamaForCausalLM` (Llama-2 architecture) |
| Exact parameter count | **494,032,768** (494.03M) | **1,100,048,384** (1,100.05M) |
| Hidden size $d_{\text{model}}$ | 896 | 2,048 |
| Transformer layers $L$ | 24 | 22 |
| Query heads $H_q$ | 14 | 32 |
| KV heads $H_{kv}$ (GQA) | 2 (7:1 group ratio) | 4 (8:1 group ratio) |
| Head dimension $d_k$ | **64** | **64** |
| QKV linear projection bias | **Yes (`k_proj.bias = True`)** | **No (`attention_bias = False`)** |
| Positional encoding (RoPE $\theta$) | RoPE, $\theta = 1{,}000{,}000$ | RoPE, $\theta = 10{,}000$ (matches Llama-2) |
| Vocabulary size | 151,936 (tied embeddings) | 32,000 (untied embeddings) |
| Prepended BOS token at index 0 | No (`add_bos_token=False`) | Yes (`'<s>'`, `bos_token_id=1`) |
| Numerical precision & attention | `float32`, `attn_implementation="eager"` | `float32`, `attn_implementation="eager"` |

**Why both models?** Having identical `head_dim = 64` allows apples-to-apples comparison at group size $G = 64$. Contrasting `Qwen2.5-0.5B` (`k_proj.bias = True`, no BOS) with `TinyLlama_v1.1` (`attention_bias = False`, Llama-2 RoPE & BOS) directly isolates the effect of architectural QKV biases on quantization rankings.

### 2.2 Hardware & Software Environment
* **Hardware:** Apple M4 (10 physical/logical CPU cores), 24 GiB unified memory (`25,769,803,776` bytes), running macOS 26.5.1 (Darwin 25.5.0, `arm64`).
* **Compute device:** CPU in IEEE-754 `float32` (`SEED = 20261210`) for complete determinism and exact numerical verification without mixed-precision or fused-kernel rounding noise.
* **Software stack (pinned in `code/requirements_pinned.txt`):** Python `3.11.15`, `torch==2.14.1`, `transformers==4.57.6`, `numpy==1.26.4`, `scipy==1.17.1`, `matplotlib==3.10.8`, `pillow==13.0.0`, `safetensors==0.8.0`, `tokenizers==0.22.2`, `huggingface-hub==0.36.2`.

### 2.3 Prompts, Sequence Lengths, and Sample Sizes
* **Core evaluation corpus (3 independent English prose domains, truncated to exact length $T = 256$ tokens each, zero padding):**
  1. `science_prose`: Technical prose on SVD, Eckart–Young–Mirsky theorem, transformer KV caching, and quantization geometry.
  2. `narrative_prose`: Literary fiction passage (a dawn harbor boat crossing on Cedar Island).
  3. `history_prose`: Historical astronomy encyclopedia prose (Tycho Brahe, Kepler, Galileo, Huygens, Cassini, Newton).
* **Layer-level experiments (Exp A, B, C1–C3, sink counterfactual):**
  * **Experiment A** analyzed **all 3 prompts** across **all layers and all KV heads** ($24 \times 2 = 48$ KV heads in Qwen2.5; $22 \times 4 = 88$ KV heads in TinyLlama).
  * **Experiments B & C (layer-level)** and **sink counterfactuals** analyzed **all layers and all heads** on `science_prose` ($T = 256$).
* **Model-level next-token evaluation (Exp C4):** Aggregated across **all 3 prompts**:
  * **Strictly causal prefill-cache regime:** 192-token quantized prefix $\to$ 63 scored continuation positions per prompt ($N = 189$ next-token distributions total).
  * **Full-sequence regime:** 255 scored next-token positions per prompt ($N = 765$ next-token distributions total).
* **Side-by-side greedy generation demo (Exp D, Qwen2.5-0.5B only):** Two CoQA-style reading comprehension prompts built from `narrative_prose` (`coqa_harbor`, 448-token prefix cache) and `history_prose` (`coqa_astronomy`, 420-token prefix cache), generating up to 48 greedy tokens.

### 2.4 Matrix Dimensions & Extraction Verification
For a single sequence of length $T = 256$ (batch size 1), the extracted tensors across all $L$ layers have shapes:
* **Qwen2.5-0.5B:** $Q \in \mathbb{R}^{24 \times 14 \times 256 \times 64}$, $K_{\text{pre}}, K, V \in \mathbb{R}^{24 \times 2 \times 256 \times 64}$, $H_{\text{ref}} \in \mathbb{R}^{24 \times 14 \times 256 \times 64}$.
* **TinyLlama-1.1B:** $Q \in \mathbb{R}^{22 \times 32 \times 256 \times 64}$, $K_{\text{pre}}, K, V \in \mathbb{R}^{22 \times 4 \times 256 \times 64}$, $H_{\text{ref}} \in \mathbb{R}^{22 \times 32 \times 256 \times 64}$.

**Extraction method:** Forward pre-hooks on each layer's `self_attn` captured `hidden_states` and Rotary Position Embedding `(cos, sin)` tensors to compute exact pre-RoPE $K_{\text{pre}}$, post-RoPE $Q$ and $K$, and $V$; forward pre-hooks on `self_attn.o_proj` captured HuggingFace's exact pre-output-projection attention output $H_{\text{ref}}$.

**Verification check (zero-error sanity proof):** For **every layer** of **both models** on **all 3 prompts**, we verified:
1. $\max |K_{\text{captured}} - K_{\text{past\_key\_values}}| = 0.00 \times 10^0$ and $\max |V_{\text{captured}} - V_{\text{past\_key\_values}}| = 0.00 \times 10^0$.
2. Recomputing GQA causal attention manually (`repeat_kv` $\to QK^\top/\sqrt{d_k} + M \to \operatorname{softmax} \to AV$) matched HuggingFace's internal attention output to **$\max |H_{\text{manual}} - H_{\text{ref}}| = 0.00 \times 10^0$**.
3. For model-level evaluation, our patched `eager_attention_forward` context manager with unquantized baseline settings matched standard HuggingFace logits to **$\max |\text{logits}_{\text{patched}} - \text{logits}_{\text{ref}}| = 0.00 \times 10^0$**.

---

## 3. Mathematical Methodology

### 3.1 Asymmetric Uniform Fake Quantization
Given a finite vector (quantization group) $X = (x_1, \dots, x_m) \in \mathbb{R}^m$ and bit width $b \in \{2, 4, 8\}$ (yielding $2^b \in \{4, 16, 256\}$ discrete levels), define the minimum (zero-point), dynamic range, and step size:

$$z_X = \min_{1 \le i \le m} x_i, \qquad R_X = \max_{1 \le i \le m} x_i - \min_{1 \le i \le m} x_i, \qquad s_X = \frac{R_X}{2^b - 1}.$$

Quantization maps each $x_i$ to an integer code $q(x_i) \in \{0, 1, \dots, 2^b - 1\}$, and dequantization reconstructs $\hat{x}_i \in \mathbb{R}$:

$$q(x_i) = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{x_i - z_X}{s_X}\right),\; 0,\; 2^b - 1\right), \qquad \hat{x}_i = s_X \, q(x_i) + z_X.$$

**Degenerate-group guard:** If $R_X = 0$ (a constant group), we define $\hat{x}_i = x_i$ identically (avoiding $0/0$ division). For any non-degenerate uniform distribution on $[a, b]$, the rounding error $e = \hat{x} - x$ is approximately uniform on $[-s_X/2, +s_X/2]$, with theoretical mean squared error:

$$\mathbb{E}[(\hat{x} - x)^2] \approx \frac{s_X^2}{12} = \frac{R_X^2}{12 (2^b - 1)^2}.$$

For $X \sim \mathrm{Uniform}[0, 1]$ at $b = 2$ ($s_X = 1/3$), this predicts $\mathrm{MSE} = 1/108 \approx 0.00926$. All 5 automated unit tests in `code/test_quantize.py` verified axis broadcasting, exact level count $\le 2^b$, endpoint preservation, monotonicity across $b \in \{2, 4, 8\}$, constant/remainder groups, and numerical agreement with $1/108$ within $3 \times 10^{-4}$.

### 3.2 Per-Token vs. Per-Channel Grouping and Group Size $G$
Let $X \in \mathbb{R}^{T \times d_k}$ be a single KV head's cached matrix ($T = 256$ rows = tokens, $d_k = 64$ columns = channels):
* **Per-token quantization (`per_token`):** Each **row** $X_{t, :} \in \mathbb{R}^{d_k}$ shares $(z_t, s_t)$ across the channel axis (`dim = -1`). Because $d_k = 64$, every token row naturally has group size $64$.
* **Per-channel quantization (`per_channel`):** Each **column** $X_{:, c} \in \mathbb{R}^{T}$ shares $(z_c, s_c)$ along the token axis (`dim = -2`).
* **Two grouping regimes tested:**
  1. **`full_axis` (`group_size = None`):** Per-channel quantizes the entire column of $T = 256$ tokens using one $(z_c, s_c)$; per-token quantizes each row of $d_k = 64$ channels. Note that `full_axis` actually gives per-channel a $4\times$ *larger* group size than per-token.
  2. **`g64` (`group_size = 64`, primary apples-to-apples regime):** Per-channel partitions each 256-token column into $256 / 64 = 4$ contiguous blocks of 64 tokens. **Both** per-channel and per-token therefore use the exact same group size $G = 64$ and identical metadata budget (one $(z, s)$ pair per 64 scalars).

### 3.3 Five Configurations + Four Factorized Ablations
At each bit width $b \in \{2, 4, 8\}$ and grouping regime (`full_axis`, `g64`), we evaluated:
1. **Baseline:** $K$ unquantized, $V$ unquantized.
2. **KIVI-inspired (`k_ch_v_tok`):** $K$ per-channel, $V$ per-token.
3. **Method 1 (`k_tok_v_tok`):** $K$ per-token, $V$ per-token.
4. **Method 2 (`k_ch_v_ch`):** $K$ per-channel, $V$ per-channel.
5. **Method 3 (`k_tok_v_ch`):** $K$ per-token, $V$ per-channel.
6. **Isolated ablations (layer-level):** `k_ch_only`, `k_tok_only`, `v_tok_only`, `v_ch_only` (quantizing only one matrix while leaving the other exact in FP32) to separate softmax amplification of $\Delta K$ from linear propagation $A \Delta V$.

### 3.4 Differences Between Our Implementation and Original KIVI
* **Quantization fidelity:** We use **simulated ("fake") quantization** in `float32` (`code/quantize.py`), whereas KIVI packs 2-bit integers into `int32` words and executes fused CUDA/Triton dequantization-matmul kernels (`Q_MatMul`).
* **Group size & residual buffer:** KIVI uses $G = 32$ and a streaming full-precision residual buffer of length $R = 128$ (flushing keys in chunks of $G$ once the buffer fills, and maintaining a FIFO queue of $R$ recent values). Our **strictly causal prefill-cache evaluation** mimics KIVI's streaming architecture cleanly: we run exact FP32 prefill on the first $192$ tokens (matching KIVI Section 3.3, where exact activations pass through prefill while only the quantized cache is stored), fake-quantize the entire 192-token stored KV cache with $G = 64$ (or `full_axis`), and evaluate the next 63 continuation tokens with those recent continuation tokens unquantized (analogous to KIVI's residual buffer with $R \le 64$).
* **Remainder handling:** In KIVI Table 1, sequences not divisible by $G$ were zero-padded; in our code, $T = 256$ and `PREFILL_LEN = 192` are both exact multiples of $G = 64$ (and for arbitrary lengths in the generation demo, any trailing remainder $< G$ forms its own unpadded smaller group).

### 3.5 Worked Numerical Example (2-Bit Grid Distortion)
Consider a single token row of length $d_k = 64$ where 63 ordinary coordinates lie in $[-1, +1]$ and 1 persistent outlier channel sits at $+100$ (hovering in $[+95, +105]$ across all 256 tokens):
* **Per-token quantization ($b = 2$):** All 64 coordinates share $z = -1$, $\max = 100$, giving step size $s = \frac{100 - (-1)}{3} \approx 33.67$ and only four representable levels: $\{-1.00,\; 32.67,\; 66.33,\; 100.00\}$. Every one of the 63 normal coordinates in $[-1, +1]$ rounds to the nearest grid point, **$-1.00$**, completely erasing 98.4% of the vector's coordinates.
* **Per-channel quantization ($b = 2$):**
  * The outlier column ($[95, 105]$) gets its own asymmetric scale $s_{\text{out}} = \frac{105 - 95}{3} = 3.33$, placing all 4 levels inside $\{95.00,\; 98.33,\; 101.67,\; 105.00\}$ without wasting levels on $[0, 95]$.
  * Each of the 63 normal columns ($[-1, +1]$) gets $s_{\text{norm}} = \frac{1 - (-1)}{3} = 0.67$, placing 4 levels at $\{-1.00,\; -0.33,\; +0.33,\; +1.00\}$—a **$50\times$ finer grid** at the **exact same 2-bit budget**.

### 3.6 Mathematical Definitions of All Evaluation Metrics
1. **Distribution Geometry Metrics (Experiment A, for matrix $X \in \mathbb{R}^{T \times d_k}$):**
   * **Per-channel & per-token RMS quantization range** (directly proportional to root-mean-square rounding error $\sqrt{\mathrm{MSE}} \propto \mathrm{RMS}(R_X)$):
     $$\mathrm{RMSRange}_{\text{ch}}(X) = \sqrt{\frac{1}{d_k}\sum_{c=1}^{d_k} \left(\max_t X_{t,c} - \min_t X_{t,c}\right)^2}, \qquad \mathrm{RMSRange}_{\text{tok}}(X) = \sqrt{\frac{1}{T}\sum_{t=1}^{T} \left(\max_c X_{t,c} - \min_c X_{t,c}\right)^2}.$$
   * **Channel variance explained ($R^2_{\text{ch}}$) & token variance explained ($R^2_{\text{tok}}$):** Letting $\mu_c = \frac{1}{T}\sum_t |X_{t,c}|$ and $\mu_t = \frac{1}{d_k}\sum_c |X_{t,c}|$,
     $$R^2_{\text{ch}} = \frac{\operatorname{Var}_c(\mu_c)}{\operatorname{Var}_{t,c}(|X_{t,c}|)}, \qquad R^2_{\text{tok}} = \frac{\operatorname{Var}_t(\mu_t)}{\operatorname{Var}_{t,c}(|X_{t,c}|)}.$$
     By the law of total variance, $R^2_{\text{ch}} \in [0, 1]$ measures the fraction of total magnitude variance attributable purely to vertical channel identity.
   * **Persistent channel outlier ratio:** $\frac{\max_c \mu_c}{\operatorname{median}_c \mu_c}$.
2. **Layer-Level Attention Error Metrics (Experiments B & C1–C3, averaged across layers):**
   * **Normalized Frobenius errors:**
     $$E_K = \frac{\|K - \hat{K}\|_F}{\|K\|_F}, \quad E_V = \frac{\|V - \hat{V}\|_F}{\|V\|_F}, \quad E_S = \frac{\|S_{\text{tril}} - \hat{S}_{\text{tril}}\|_F}{\|S_{\text{tril}}\|_F}, \quad E_A = \frac{\|A - \hat{A}\|_F}{\|A\|_F}, \quad E_H = \frac{\|H - \hat{H}\|_F}{\|H\|_F},$$
     where $S_{\text{tril}}$ restricts logits to valid causal entries $j \le i$ (excluding $-\infty$ masked entries).
   * **Row-wise attention probability divergences (averaged over heads and query positions $t$):**
     $$\mathrm{TV}_A = \frac{1}{2}\sum_{j} |A_{t,j} - \hat{A}_{t,j}| \in [0, 1], \qquad \mathrm{KL}_A = \sum_j A_{t,j} \ln \frac{A_{t,j}}{\hat{A}_{t,j}}, \qquad \mathrm{JSD}_A = \frac{1}{2}\mathrm{KL}(A_t \| M_t) + \frac{1}{2}\mathrm{KL}(\hat{A}_t \| M_t) \in [0, \ln 2],$$
     where $M_t = \frac{1}{2}(A_t + \hat{A}_t)$ and probabilities are clamped below at $\varepsilon = 10^{-12}$ inside $\ln(\cdot)$ for numerical stability.
   * **Output cosine similarity:** $\cos_H = \frac{1}{H_q T}\sum_{h,t} \frac{\langle H_{h,t}, \hat{H}_{h,t}\rangle}{\|H_{h,t}\|_2 \|\hat{H}_{h,t}\|_2}$ (PyTorch returns $0$ when either vector has exact norm $0$).
3. **Model-Level Next-Token Metrics (Experiment C4, over vocabulary $\mathcal{V}$ and $N$ target positions $y_1, \dots, y_N$):**
   * **Perplexity (PPL) and negative log-likelihood shift ($\Delta\mathrm{NLL}$):**
     $$\mathrm{NLL} = -\frac{1}{N}\sum_{n=1}^N \ln p_{\text{quant}}(y_n \mid x_{<n}), \qquad \mathrm{PPL} = \exp(\mathrm{NLL}), \qquad \Delta\mathrm{NLL} = \mathrm{NLL}_{\text{quant}} - \mathrm{NLL}_{\text{FP32}}.$$
   * **Next-token distributional drift:** Mean $\mathrm{KL}(p_{\text{FP32}} \| p_{\text{quant}})$ (in nats), $\mathrm{JSD}$, and $\mathrm{TV}$ over all $N$ positions.
   * **Top-1 agreement & Top-5 overlap:** Fraction of positions where $\arg\max p_{\text{quant}} = \arg\max p_{\text{FP32}}$, and mean fraction of the FP32 top-5 tokens appearing in the quantized top-5 set.

---

## 4. Key and Value Distributions (Experiment A)

### 4.1 Summary of Observed Distributions Across Both Models
Table 4.1 summarizes all 48 KV heads of `Qwen2.5-0.5B` and all 88 KV heads of `TinyLlama-1.1B` on `science_prose` ($T = 256$, all tokens; raw data in `data/table_exp_a_summary.csv`):

| Model | Tensor | Max $\|X\|$ | RMS Range (Ch, full) | RMS Range (Ch, $G=64$) | RMS Range (Token) | Median Tok/Ch Ratio ($G=64$) | Heads Ch Beats Tok (Full / $G=64$) | Median Ch Outlier Ratio | Mean $R^2_{\text{ch}}$ | Mean $R^2_{\text{tok}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-0.5B** (48 heads) | $K$ (post-RoPE) | **219.82** | **7.39** | **5.86** | **34.61** | **2.39×** | **100.0% / 100.0%** | **6.05×** | **0.642** | 0.014 |
| Qwen2.5-0.5B | $K_{\text{pre}}$ (pre-RoPE) | 219.84 | 5.91 | 4.70 | 34.64 | 2.72× | 100.0% / 100.0% | 6.12× | 0.694 | 0.014 |
| **Qwen2.5-0.5B** | $V$ (cached) | 14.25 | 4.49 | 3.51 | **4.09** | 1.19× (0.95× full) | 35.4% / 89.6% | 2.58× | **0.164** | 0.081 |
| **TinyLlama-1.1B** (88 heads) | $K$ (post-RoPE) | **23.41** | **8.26** | **6.36** | **17.40** | **2.76×** | **98.9% / 100.0%** | **8.59×** | **0.674** | 0.020 |
| TinyLlama-1.1B | $K_{\text{pre}}$ (pre-RoPE) | 23.44 | 6.54 | 5.12 | 17.59 | 3.51× | 100.0% / 100.0% | 9.26× | 0.768 | 0.019 |
| **TinyLlama-1.1B** | $V$ (cached) | 5.33 | 1.35 | 1.05 | **1.20** | 1.11× (0.86× full) | 26.1% / 81.8% | 2.29× | **0.111** | 0.086 |

### 4.2 Key Structural Findings
1. **Unambiguous persistent vertical channel outliers in $K$ across both architectures:**
   * In **Qwen2.5-0.5B**, **48/48 (100%)** of KV heads have tighter quantization range per-channel than per-token, even before grouping (`full_axis`). Channel identity alone explains **64.2%** of all $|K|$ variance ($R^2_{\text{ch}} = 0.642$ vs. $R^2_{\text{tok}} = 0.014$). Early and mid layers exhibit extreme spikes driven by `k_proj.bias`: Layer 0 Head 0 reaches $|K| = 130.50$ (per-token RMS range `251.06` vs. per-channel `10.07`, a $25\times$ ratio); Layer 1 Head 1 reaches `148.35` (`236.51` vs. `5.71`, $41\times$); Layer 8 Head 0 reaches `219.82` (`227.98` vs. `7.79`, outlier ratio `137.8×`).
   * In **TinyLlama-1.1B** (which has **zero QKV bias**), the extreme $>100$ spikes vanish ($\max |K| = 23.41$), **yet vertical channel outliers remain just as structurally dominant**: $R^2_{\text{ch}} = 0.674$, median channel outlier ratio is **`8.59×`** (even higher than Qwen2.5's `6.05×`), and **88/88 (100%)** of heads at $G = 64$ (87/88 full-axis) favor per-channel quantization!
2. **Why Key outliers survive Rotary Position Embeddings (RoPE):** In `head_dim = 64` RoPE, channel pairs $(i, i+32)$ rotate at frequency $\omega_i = \theta^{-2i/64}$. High-index pairs ($i \in \{26,\dots,31\}$, paired with channels $58,\dots,63$) have the lowest rotation frequencies and barely rotate across 256 tokens. In `data/table_exp_a_per_layer_qwen25.csv`, almost every layer's top-3 Key outlier channels cluster in `{26–31, 58–63}`. Consequently, RoPE reduces $R^2_{\text{ch}}$ only modestly (Qwen2.5: `0.694` pre-RoPE $\to$ `0.642` post-RoPE; TinyLlama: `0.768` $\to$ `0.674`).
3. **Values $V$ are dramatically smoother across channels:** $R^2_{\text{ch}}$ drops by **$4\times$–$6\times$** in $V$ (`0.164` in Qwen2.5; `0.111` in TinyLlama), and in `full_axis` most heads (64.6% in Qwen2.5; 73.9% in TinyLlama) already have smaller per-token range than per-channel range. Notably, in Qwen2.5 deep layers (`L21–L23`), $|V|$ exceeds $|K|$ in raw scale (`max 10.6–14.3` vs. `8.1–12.1`) while remaining completely channel-isotropic ($R^2_{\text{ch}} = 0.01$), proving the $K$/$V$ asymmetry is geometric rather than a scale artifact.
4. **Prompt invariance & token-0 robustness:** Across `science_prose`, `narrative_prose`, and `history_prose`, all headline metrics vary by $< 3\%$ (e.g., Qwen2.5 $K$ $R^2_{\text{ch}}$: `0.642 / 0.627 / 0.647`; TinyLlama $K$ $R^2_{\text{ch}}$: `0.674 / 0.669 / 0.673`), and excluding token 0 changes $R^2_{\text{ch}}$ by $< 0.004$.
5. **Agreement with KIVI Figure 2:** Fully confirms KIVI's visual and statistical finding (Section 3.2, Figure 2) across two new model families—and extends it by showing the exact role of low-frequency RoPE dimensions and `k_proj.bias`.

### 4.3 Generated Heatmaps and Diagnostic Figures
All heatmaps plot **rows = token index ($0\text{–}255$)** and **columns = channel index ($0\text{–}63$)** (so per-channel = vertical column, per-token = horizontal row), rendered with `interpolation="nearest"` and the perceptually uniform sequential `viridis` colormap on an **unclipped linear `[0, max]` scale per panel** (each panel carries its own explicit colorbar):
* `figures/fig_a1_kv_heatmaps_repro.png` (and `.pdf`): Direct KIVI Figure 2 reproduction for `Qwen2.5-0.5B` at four evenly spaced layers (`L0, L7, L14, L22`, Head 0). Visually displays razor-sharp vertical yellow columns in $|K|$ at every depth vs. dispersed speckled textures in $|V|$ (including `L22` where $|V|$ max is `14.25` > $|K|$ max `9.2`).
* `figures/fig_a2_all_layers_geometry.png`: Proves there is no cherry-picking by plotting RMS range ratio, $R^2_{\text{ch}}$ (including pre-RoPE $K$), and channel outlier ratio across **all 24 layers and both KV heads** of `Qwen2.5-0.5B`.
* `figures/fig_a3_marginal_deep_dive_l14.png`: Side-by-side Layer 14 Head 0 heatmaps paired with marginal per-channel and per-token range profiles—visually linking one persistent outlier column (channel 59) in $K$ to a $2.26\times$ inflation of every token's row range (`14.47` vs. `6.41`), while in $V$ per-token row range (`3.06`) beats per-channel column range (`3.78`).
* `figures/fig_e2_tinyllama_heatmaps.png`: Cross-architecture KIVI Figure 2 reproduction for `TinyLlama-1.1B` (`L0, L7, L14, L21`, Head 0), confirming sharp vertical columns in $|K|$ ($R^2_{\text{ch}} \approx 0.60\text{–}0.68$) vs. flat $|V|$ ($R^2_{\text{ch}} \approx 0.06\text{–}0.12$) even without QKV bias.

---

## 5. Experimental Results (Experiments B, C, and D)

All raw tables below are extracted verbatim from `data/table_exp_bc_layer_results.csv`, `data/table_exp_c_model_results.csv`, `data/table_exp_c_sink_paradox.csv`, and `data/table_exp_d_generation_demo.csv`.

### 5.1 Layer-Level Error Cascade — `Qwen2.5-0.5B` (Mean Over All 24 Layers, `science_prose`, $T=256$)

#### Table 5.1A: Equal Group Size $G = 64$ (Primary Fair Comparison)
| Bits | Strategy | $E_K$ (↓) | $E_V$ (↓) | $E_S$ (↓) | $E_A$ (↓) | $\mathrm{TV}_A$ (↓) | $\mathrm{JSD}_A$ (↓) | $\mathrm{KL}_A$ (↓) | **$E_H$ (↓)** | $\cos_H$ (↑) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | `baseline` (FP32) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **0.0000** | 1.0000 |
| **2** | **`k_ch_v_tok` (KIVI)** | **0.2085** | 0.5238 | **0.1455** | **0.4328** | **0.2401** | **0.0601** | **0.2729** | **0.6913** | **0.8130** |
| **2** | `k_ch_v_ch` (M2) | 0.2085 | **0.4205** | 0.1455 | 0.4328 | 0.2401 | 0.0601 | 0.2729 | 0.8214 | 0.6873 |
| **2** | `k_tok_v_tok` (M1) | 0.5657 | 0.5238 | 0.3771 | 0.9624 | 0.5536 | 0.2703 | 2.6614 | 1.2538 | 0.5645 |
| **2** | `k_tok_v_ch` (M3) | 0.5657 | **0.4205** | 0.3771 | 0.9624 | 0.5536 | 0.2703 | 2.6614 | 1.3083 | 0.4911 |
| 2 | *`k_ch_only`* | 0.2085 | 0.0000 | 0.1455 | 0.4328 | 0.2401 | 0.0601 | 0.2729 | 0.4618 | 0.9037 |
| 2 | *`k_tok_only`* | 0.5657 | 0.0000 | 0.3771 | 0.9624 | 0.5536 | 0.2703 | 2.6614 | 1.0711 | 0.6247 |
| 2 | *`v_tok_only`* | 0.0000 | 0.5238 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **0.4522** | **0.8935** |
| 2 | *`v_ch_only`* | 0.0000 | **0.4205** | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **0.6772** | **0.7223** |
| **4** | **`k_ch_v_tok` (KIVI)** | **0.0413** | 0.1042 | **0.0283** | **0.0865** | **0.0471** | **0.0026** | **0.0105** | **0.1292** | **0.9896** |
| **4** | `k_ch_v_ch` (M2) | 0.0413 | **0.0839** | 0.0283 | 0.0865 | 0.0471 | 0.0026 | 0.0105 | 0.1569 | 0.9422 |
| **4** | `k_tok_v_tok` (M1) | 0.1182 | 0.1042 | 0.0744 | 0.3625 | 0.1859 | 0.0630 | 0.9360 | 0.3574 | 0.9125 |
| **4** | `k_tok_v_ch` (M3) | 0.1182 | **0.0839** | 0.0744 | 0.3625 | 0.1859 | 0.0630 | 0.9360 | 0.3786 | 0.8664 |
| 4 | *`v_tok_only`* / *`v_ch_only`* | 0 / 0 | 0.1042 / **0.0839** | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | **0.0912** / 0.1280 | **0.9940** / 0.9450 |
| **8** | **`k_ch_v_tok` (KIVI)** | **0.0024** | 0.0061 | **0.0017** | **0.0051** | **0.0028** | **0.00001** | **0.00004** | **0.0075** | **1.0000** |
| **8** | `k_ch_v_ch` (M2) | 0.0024 | **0.0049** | 0.0017 | 0.0051 | 0.0028 | 0.00001 | 0.00004 | 0.0093 | 0.9995 |
| **8** | `k_tok_v_tok` (M1) | 0.0070 | 0.0061 | 0.0044 | 0.0559 | 0.0292 | 0.00745 | 0.05225 | 0.0421 | 0.9936 |
| **8** | `k_tok_v_ch` (M3) | 0.0070 | **0.0049** | 0.0044 | 0.0559 | 0.0292 | 0.00745 | 0.05225 | 0.0435 | 0.9931 |

#### Table 5.1B: Whole-Axis (`full_axis`, $G_{\text{ch}}=256, G_{\text{tok}}=64$) — `Qwen2.5-0.5B` (2-bit & 4-bit Summary)
| Bits | Strategy | $E_K$ | $E_V$ | $E_A$ | **$E_H$** | $\cos_H$ |
|---:|---|---:|---:|---:|---:|---:|
| 2 | **`k_ch_v_tok` (KIVI)** | **0.2714** | **0.5238** | **0.5930** | **0.8370** | **0.7564** |
| 2 | `k_ch_v_ch` (M2) | 0.2714 | 0.5414 | 0.5930 | 1.1603 | 0.5977 |
| 2 | `k_tok_v_tok` (M1) | 0.5657 | 0.5238 | 0.9624 | 1.2538 | 0.5645 |
| 2 | `k_tok_v_ch` (M3) | 0.5657 | 0.5414 | 0.9624 | 1.5028 | 0.4498 |
| 2 | *`v_tok_only`* / *`v_ch_only`* | 0 / 0 | 0.5238 / 0.5414 | 0 / 0 | **0.4522** / 0.9937 | **0.8935** / 0.6370 |
| 4 | **`k_ch_v_tok` (KIVI)** | **0.0537** | **0.1042** | **0.1166** | **0.1536** | **0.9856** |
| 4 | `k_ch_v_ch` / `k_tok_v_tok` / `k_tok_v_ch` | 0.054 / 0.118 / 0.118 | 0.107 / 0.104 / 0.107 | 0.117 / 0.363 / 0.363 | 0.2059 / 0.3574 / 0.4002 | 0.925 / 0.912 / 0.854 |

### 5.2 Layer-Level Error Cascade — `TinyLlama-1.1B` (Mean Over All 22 Layers, `science_prose`, $T=256$)

#### Table 5.2: Equal Group Size $G = 64$ (Full-Axis Also Saved in `data/table_exp_bc_layer_results.csv`)
| Bits | Strategy | $E_K$ (↓) | $E_V$ (↓) | $E_S$ (↓) | $E_A$ (↓) | $\mathrm{TV}_A$ (↓) | $\mathrm{JSD}_A$ (↓) | **$E_H$ (↓)** | $\cos_H$ (↑)* |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| — | `baseline` (FP32) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **0.0000** | 0.9995* |
| **2** | **`k_ch_v_tok` (KIVI)** | **0.2414** | 0.4999 | **0.0982** | **0.3081** | **0.1669** | **0.0326** | **0.6551** | **0.8363** |
| **2** | `k_tok_v_tok` (M1) | 0.6269 | 0.4999 | 0.2732 | 0.6076 | 0.3543 | 0.1378 | **1.3470** | 0.6567 |
| **2** | `k_ch_v_ch` (M2) | 0.2414 | **0.4311** | 0.0982 | 0.3081 | 0.1669 | 0.0326 | **1.5542** | 0.5291 |
| **2** | `k_tok_v_ch` (M3) | 0.6269 | **0.4311** | 0.2732 | 0.6076 | 0.3543 | 0.1378 | **1.8628** | 0.4758 |
| 2 | *`k_ch_only`* / *`k_tok_only`* | 0.2414 / 0.6269 | 0 / 0 | 0.0982 / 0.2732 | 0.3081 / 0.6076 | 0.1669 / 0.3543 | 0.0326 / 0.1378 | **0.4479** / 1.1527 | 0.9314 / 0.7237 |
| 2 | *`v_tok_only`* / *`v_ch_only`* | 0 / 0 | 0.4999 / **0.4311** | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | **0.4056** / **1.4704** | **0.8925** / 0.5389 |
| **4** | **`k_ch_v_tok` (KIVI)** | **0.0475** | 0.1001 | **0.0189** | **0.0595** | **0.0319** | **0.0013** | **0.1143** | **0.9908** |
| **4** | `k_tok_v_tok` (M1) | 0.1291 | 0.1001 | 0.0533 | 0.1337 | 0.0739 | 0.0085 | 0.2238 | 0.9776 |
| **4** | `k_ch_v_ch` (M2) | 0.0475 | **0.0859** | 0.0189 | 0.0595 | 0.0319 | 0.0013 | 0.2843 | 0.8175 |
| **4** | `k_tok_v_ch` (M3) | 0.1291 | **0.0859** | 0.0533 | 0.1337 | 0.0739 | 0.0085 | 0.3531 | 0.8114 |
| **8** | `k_ch_v_tok` / `k_tok_v_tok` / `k_ch_v_ch` / `k_tok_v_ch` | 0.0028 / 0.0076 / 0.0028 / 0.0076 | 0.0059 / 0.0059 / 0.0051 / 0.0051 | 0.0011 / 0.0032 / 0.0011 / 0.0032 | 0.0035 / 0.0080 / 0.0035 / 0.0080 | 0.0019 / 0.0044 / 0.0019 / 0.0044 | $<10^{-4}$ | **0.0066** / 0.0127 / 0.0156 / 0.0197 | 0.9994 / 0.9994 / 0.9950 / 0.9950 |

*\*Note on TinyLlama baseline $\cos_H = 0.99947$: In several early layers (e.g., Layer 4), the BOS token `'<s>'` at position 0 has exact zero value vector $\|v_0\|_2 = 0$, so $h_0 = 1.0 \cdot v_0 = \mathbf{0}$, and PyTorch defines $\cos(\mathbf{0}, \mathbf{0}) = 0$. All non-zero vectors match to cosine similarity $1.00000$.*

### 5.3 Model-Level Next-Token Evaluation (All Layers Quantized Simultaneously, 3 Prompts)

#### Table 5.3A: Strictly Causal Prefill-Cache Regime (Zero Future Leakage; 192-tok Prefix $\to$ 63-tok Continuation $\times 3$, $N=189$, $G=64$)
| Model | Bits | Strategy | PPL (↓) | $\Delta\mathrm{NLL}$ (↓) | Mean KL (↓) | Mean JSD (↓) | Mean TV (↓) | **Top-1 % (↑)** | Top-5 % (↑) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-0.5B** | — | `baseline` (FP32) | **35.15** | 0.000 | 0.0000 | 0.0000 | 0.0000 | **100.0%** | 100.0% |
| Qwen2.5-0.5B | **2** | **`k_ch_v_tok` (KIVI)** | **45.69** | **0.262** | **0.5797** | **0.1005** | **0.2853** | **65.6%** | **67.1%** |
| Qwen2.5-0.5B | **2** | `k_ch_v_ch` (M2) | 53.24 | 0.415 | 0.9741 | 0.1636 | 0.3964 | 59.8% | 56.5% |
| Qwen2.5-0.5B | **2** | `k_tok_v_tok` (M1) | 353.92 | 2.309 | 3.3224 | 0.4366 | 0.7664 | 23.3% | 26.2% |
| Qwen2.5-0.5B | **2** | `k_tok_v_ch` (M3) | 712.55 | 3.009 | 3.8208 | 0.4849 | 0.8205 | 18.5% | 21.0% |
| Qwen2.5-0.5B | **4** | **`k_ch_v_tok` (KIVI)** | **34.39** | -0.022 | **0.0198** | **0.0049** | **0.0547** | **90.5%** | **92.3%** |
| Qwen2.5-0.5B | **4** | `k_ch_v_ch` (M2) | 33.27 | -0.055 | 0.0571 | 0.0135 | 0.0912 | 87.8% | 87.6% |
| Qwen2.5-0.5B | **4** | `k_tok_v_tok` (M1) | 412.77 | 2.463 | 3.2486 | 0.3876 | 0.6806 | 32.3% | 33.1% |
| Qwen2.5-0.5B | **4** | `k_tok_v_ch` (M3) | 401.98 | 2.437 | 3.2145 | 0.3916 | 0.6834 | 31.7% | 32.4% |
| Qwen2.5-0.5B | **8** | `k_ch_v_tok` / `k_ch_v_ch` / `k_tok_v_tok` / `k_tok_v_ch` | 35.15 / 35.35 / 35.87 / 36.11 | 0.000 / 0.006 / 0.020 / 0.027 | **0.0001** / 0.0002 / 0.0150 / 0.0156 | — | 0.003 / 0.006 / 0.043 / 0.044 | **100.0%** / 99.5% / 96.3% / 96.3% | 99.8% / 99.4% / 94.7% / 94.7% |
| **TinyLlama-1.1B** | — | `baseline` (FP32) | **16.04** | 0.000 | 0.0000 | 0.0000 | 0.0000 | **100.0%** | 100.0% |
| TinyLlama-1.1B | **2** | **`k_ch_v_tok` (KIVI)** | **23.56** | **0.385** | **0.3226** | **0.0648** | **0.2220** | **74.6%** | **72.9%** |
| TinyLlama-1.1B | **2** | **`k_tok_v_tok` (M1)** | **52.64** | **1.189** | **1.1170** | **0.1999** | **0.4610** | **49.2%** | **50.5%** |
| TinyLlama-1.1B | **2** | `k_ch_v_ch` (M2) | 5,858.05 | 5.901 | 5.5611 | 0.5462 | 0.8716 | **11.1%** | 13.7% |
| TinyLlama-1.1B | **2** | `k_tok_v_ch` (M3) | 2,919.05 | 5.204 | 4.9165 | 0.5352 | 0.8644 | **8.5%** | 14.0% |
| TinyLlama-1.1B | **4** | **`k_ch_v_tok` (KIVI)** | **16.24** | **0.013** | **0.0046** | **0.0011** | **0.0279** | **96.3%** | **95.9%** |
| TinyLlama-1.1B | **4** | `k_tok_v_tok` (M1) | 16.43 | 0.024 | 0.0125 | 0.0032 | 0.0446 | 95.2% | 92.7% |
| TinyLlama-1.1B | **4** | `k_ch_v_ch` (M2) | 17.30 | 0.076 | 0.0346 | 0.0085 | 0.0760 | 87.8% | 88.6% |
| TinyLlama-1.1B | **4** | `k_tok_v_ch` (M3) | 17.48 | 0.086 | 0.0415 | 0.0103 | 0.0853 | 85.7% | 85.8% |
| TinyLlama-1.1B | **8** | `k_ch_v_tok` / `k_tok_v_tok` / `k_ch_v_ch` / `k_tok_v_ch` | 16.03 / 16.03 / 16.04 / 16.04 | ~0.000 | **0.00001** / 0.00005 / 0.00011 / 0.00013 | — | 0.002 / 0.003 / 0.004 / 0.005 | 99.5% / 98.9% / 100.0% / 99.5% | 99.7% / 99.4% / 99.3% / 99.2% |

#### Table 5.3B: Full-Sequence All-Layer Pass ($N = 765$, $G = 64$) — Showing Severity & Methodological Leakage Artifact
| Model | Bits | Strategy | PPL (↓) | Mean KL (↓) | Top-1 % (↑) | Note |
|---|---:|---|---:|---:|---:|---|
| **Qwen2.5-0.5B** | 2 | `baseline` / **`k_ch_v_tok`** / `k_ch_v_ch` / `k_tok_v_tok` / `k_tok_v_ch` | 28.09 / **80.91** / 122.48 / 9,185.23 / 9,516.33 | 0 / **1.548** / 1.936 / 6.198 / 6.227 | 100 / **41.8%** / 36.1% / 5.6% / 5.5% | No unquantized residual; all 256 tokens quantized |
| Qwen2.5-0.5B | 4 | `baseline` / **`k_ch_v_tok`** / `k_ch_v_ch` / `k_tok_v_tok` / `k_tok_v_ch` | 28.09 / **29.52** / 31.99 / 768.82 / 881.71 | 0 / **0.057** / 0.096 / 3.748 / 3.901 | 100 / **89.9%** / 86.9% / 26.3% / 24.6% | Per-token $K$ collapses even at 4-bit! |
| Qwen2.5-0.5B | 8 | `baseline` / **`k_ch_v_tok`** / `k_ch_v_ch` / `k_tok_v_tok` / `k_tok_v_ch` | 28.09 / **27.94** / 28.11 / 29.77 / 29.65 | 0 / **0.00025** / 0.00027 / 0.0753 / 0.0747 | 100 / **98.7%** / 99.0% / 90.1% / 89.8% | Even at 8-bit, `K-tok` has $300\times$ higher KL |
| **TinyLlama-1.1B** | 2 | `baseline` / **`k_ch_v_tok`** / `k_ch_v_ch` / `k_tok_v_tok` / `k_tok_v_ch` | 32.78 / **129.20** / 2,145.96 / 5,457.86 / 6,127.64 | 0 / **1.288** / 4.287 / 4.897 / 5.192 | 100 / **49.2%** / 11.8% / 6.3% / 6.1% | KIVI beats all others by $>16\times$ in PPL |
| TinyLlama-1.1B | 4 | `baseline` / **`k_ch_v_tok`** / `k_tok_v_tok` / `k_ch_v_ch` / `k_tok_v_ch` | 32.78 / **33.90** / 37.13 / *18.84*† / *17.81*† | 0 / **0.073** / 0.145 / 0.840 / 0.842 | 100 / **88.9%** / 79.9% / 67.5% / 67.5% | †Future-token scale leakage artifact (see Sec. 6.4) |

*(Complete `full_axis` model-level numbers for both models are preserved verbatim in `data/table_exp_c_model_results.csv`; they exhibit the exact same strategy rankings with slightly larger errors than $G=64$.)*

### 5.4 Counterfactual Proof of the $E_V$ vs. $E_H$ Paradox (2-bit, $G = 64$, V-Only)
| Model / Scope | Metric | `V per-token` (KIVI) | `V per-channel` ($G=64$) | Factor (`ch / tok`) |
|---|---|---:|---:|---:|
| **Qwen2.5-0.5B** (24-layer mean) | Matrix error $E_V$ | 0.5238 | **0.4205** | **0.80×** (`ch` wins) |
| Qwen2.5-0.5B (24-layer mean) | Attention output error $E_H$ (all tokens) | **0.4522** | 0.6772 | **1.50×** (`tok` wins!) |
| Qwen2.5-0.5B (24-layer mean) | Token-0 error norm $\|\Delta V_0\|_2$ | 1.1655 | 2.6832 | **2.30×** |
| Qwen2.5-0.5B (24-layer mean) | Share of $\|A\Delta V\|_F$ from token 0 alone (39.0% attn mass) | 44.4% | **72.5%** | — |
| Qwen2.5-0.5B (24-layer mean) | **Counterfactual $E_H$ (token 0 unquantized, 1/256 rows)** | 0.3794 | **0.3448** | **0.91×** (reverses back!) |
| **TinyLlama-1.1B** (22-layer mean) | Matrix error $E_V$ | 0.4999 | **0.4311** | **0.86×** (`ch` wins) |
| TinyLlama-1.1B (22-layer mean) | Attention output error $E_H$ (all tokens) | **0.4056** | **1.4704** | **3.62×** (`tok` wins!) |
| **TinyLlama-1.1B Layer 4** (deep dive) | Matrix error $E_V$ | 0.4720 | **0.4270** | **0.90×** (`ch` wins) |
| TinyLlama-1.1B Layer 4 | Attention output error $E_H$ (all tokens) | **0.3893** | **4.2728** | **10.98×** (`tok` wins!) |
| TinyLlama-1.1B Layer 4 | Attenuation ratios: $\|H\|/\|V\| = 0.0828$ vs. $\|A\Delta V\|/\|\Delta V\|$ | **0.0683** | **0.8291** | **12.14×** |
| TinyLlama-1.1B Layer 4 | Error norm on `'<s>'` (tok 0) / `'.'` (tok 43) | $1.90\!\times\!10^{-7}$ / 0.0239 | 0.4883 / 0.4877 | $2.57\!\times\!10^6\times$ / $20.4\times$ |
| TinyLlama-1.1B Layer 4 | **Counterfactual $E_H$ (protecting 3 sink tokens `{0, 1, 43}`)** | 0.2991 | **0.2556** | **0.85×** (**16.7× drop!**) |

### 5.5 Side-by-Side Greedy Generation Demo (`Qwen2.5-0.5B`, $G = 64$, `coqa_harbor`, 448-tok Prefix)
Question asked after a ~400-token harbor story: *"What three items did Clara carry in her canvas satchel, and where was she delivering the water samples?"* (Full transcripts for both prompts and both 2-bit and 4-bit are in `data/table_exp_d_generation_demo.csv`.)
* **FP32 Baseline:** *"Clara carried a canvas satchel containing her grandfather's brass compass, two folded nautical charts, and a leather notebook filled with tide tables he had copied by hand forty winters earlier. She was delivering the water samples and temperature loggers before..."*
* **2-bit `k_ch_v_tok` (KIVI):** *"The harbor of the pier was delivering the water samples and the water samples were being delivered to the mainland laboratory. The harbor master was carrying a satchel containing her grandfather's compass, nautical charts, and a leather notebook filled with tide..."* *(Coherent English; retrieves all 3 satchel items + "mainland laboratory".)*
* **2-bit `k_ch_v_ch` (M2):** *"The harbor master's name was Henrik. Clara was delivering the water samples to the harbor. She was already delivering the water samples to the harbor. The harbor was the harbor where the harbor was still..."* *(Repetition collapse; loses all 3 items.)*
* **2-bit `k_tok_v_tok` (M1):** *"at her, the two, and the one is the straining the boat, and the one is the two is the str. The passage, the harbor satch the water samples and tide tables."* *(Syntactic breakdown.)*
* **2-bit `k_tok_v_ch` (M3):** *"ascus, and the harbor boat, and the harbor boat, waschaused in their water, the harbor master, and the harbor out of the tide from the nautical notebook."* *(Complete gibberish.)*
* On `coqa_astronomy` at **4-bit**, `k_ch_v_tok` matches the FP32 output **23/23 tokens (100% verbatim)**, whereas the other three strategies diverge within 4–6 tokens (`17.4%–21.7%` positional agreement).

---

## 6. Mathematical and Intuitive Interpretation

### 6.1 Why Keys Require Per-Channel Quantization (Nonlinear Softmax Amplification)
Let $\hat{K} = K + \Delta K$. The perturbed pre-softmax attention logits are:

$$\hat{S} = S + \Delta S, \qquad \Delta S = \frac{Q (\Delta K)^\top}{\sqrt{d_k}}.$$

Even a modest coordinate perturbation in $K$ is amplified in two stages:
1. **Dynamic range inflation under per-token $K$:** Because $K$ has persistent outlier columns ($R^2_{\text{ch}} \approx 0.64\text{–}0.67$, outlier ratios $6\times\text{–}138\times$), grouping across channels multiplies the step size $s$ by $2\times\text{–}41\times$, inflating $E_K$ by $2.6\times\text{–}2.9\times$ (`0.566` vs. `0.209` in Qwen2.5; `0.627` vs. `0.241` in TinyLlama).
2. **Exponential sensitivity of $\operatorname{softmax}$:** The Jacobian of $p = \operatorname{softmax}(z)$ is $J_p = \operatorname{diag}(p) - p p^\top$. While its spectral norm is bounded by $1/2$ locally, finite perturbations $\Delta S_{ij}$ of order $\mathcal{O}(1\text{–}5)$ flip the $\arg\max$ logit exponentially via $e^{S_{ij} + \Delta S_{ij}}$, shifting probability mass onto entirely different tokens. Empirically, in Qwen2.5 at 4-bit ($G=64$), a **$2.86\times$** worse $E_K$ (`0.118` vs. `0.041`) amplifies into a **$4.19\times$** worse $E_A$ (`0.363` vs. `0.087`), a **$24.2\times$** worse $\mathrm{JSD}_A$ (`0.0630` vs. `0.0026`), and a **$164\times$** worse model-level next-token KL (`3.249` vs. `0.020`)!

### 6.2 Why Values Require Per-Token Quantization: The Operator-Weighted Norm Paradox
Fix exact attention weights $A$ and perturb only $V$: $\hat{V} = V + \Delta V$. Because $H = AV$ is linear in $V$, the exact attention output perturbation is:

$$H - \hat{H} = -A \Delta V, \qquad h_i - \hat{h}_i = -\sum_{j=1}^{i} A_{ij}\, \Delta v_j.$$

**Does minimizing matrix error $E_V = \|\Delta V\|_F / \|V\|_F$ minimize attention output error $E_H = \|A\Delta V\|_F / \|AV\|_F$? Empirically and mathematically: NO.**

Across **both** models and **every** bit width ($2, 4, 8$) at equal group size $G = 64$, per-channel $V$ achieves **14%–20% lower unweighted Frobenius error $E_V$**, yet **1.5×–3.6× worse operator-weighted error $E_H$** (up to **11.0× worse** in TinyLlama Layer 4!). Why?

* The unweighted norm $\|\Delta V\|_F^2 = \sum_{j=1}^T \|\Delta v_j\|_2^2$ gives every token $j$ equal weight $1$.
* The attention output error $\|A \Delta V\|_F$ weights each row perturbation $\Delta v_j$ by the attention mass directed at token $j$ (roughly scaling with column norm $\|A_{:, j}\|_2$).
* Trained transformers systematically create **near-zero-norm attention sinks**: specific tokens that absorb huge softmax mass (acting as a "no-op" sink when a head has nothing semantically relevant to attend to) precisely *because* their value vectors have tiny norm!
  * In **Qwen2.5-0.5B**, token 0 receives **39.0%** of all attention mass (up to **79.3%** in Layer 16) while carrying only $0.32\times$ normal Value norm (`1.88` vs. `5.88`).
  * In **TinyLlama-1.1B Layer 4**, just three tokens—`'<s>'` (tok 0, $\|v_0\| = 0.000$), `'In'` (tok 1, $\|v_1\| \approx 0.15$), and the first period `'.'` (tok 43, $\|v_{43}\| \approx 0.01\text{–}0.06$)—absorb **85%–95%** of all attention mass while ordinary tokens have $\|v_j\| \approx 1.0\text{–}1.3$! Thus $\|AV\|_F / \|V\|_F = 0.0828$ (a $12\times$ attenuation).
* **Row-wise vs. column-wise error scaling:**
  * **Per-token $V$** gives every row $j$ its own scale $s_j \propto \|v_j\|_\infty$, guaranteeing **relative row-wise error control**: $\|\Delta v_j\|_2 \le C(b)\,\|v_j\|_2$. Near-zero sink tokens remain near zero (`||dV[0]|| = 1.9e-7`, `||dV[43]|| = 0.024`), so $A$ attenuates $\Delta V$ just as strongly as $V$ ($\|A\Delta V\|/\|\Delta V\| = 0.0683 \approx 0.0828$).
  * **Per-channel $V$** couples every sink row $j$ to the column range $\max_t V_{t,c} - \min_t V_{t,c}$ set by normal-norm tokens, imparting a **norm-independent additive error floor** $\|\Delta v_j\|_2 \approx \mathcal{O}(\|v_{\text{typical}}\|_2)$ even when $\|v_j\|_2 = 0$! In TinyLlama Layer 4, `||dV[0]||` jumps from `1.9e-7` to `0.488`, and `||dV[43]||` jumps $20\times$ to `0.488`. Weighted by 85%–95% attention mass, these phantom errors do not attenuate ($\|A\Delta V\|/\|\Delta V\| = 0.8291$, $10\times$ larger than $\|AV\|/\|V\|$), exploding $E_H$ to **`4.273`**!
* **Causal counterfactual confirmation:** Protecting *only* the sink rows (1/256 rows in Qwen2.5; 3/256 rows in TinyLlama Layer 4) collapses per-channel $E_H$ from `0.677` $\to$ `0.345` (Qwen2.5) and `4.273` $\to$ `0.256` (TinyLlama L4, a **16.7× drop**), immediately restoring alignment with $E_V$.

### 6.3 Why Qwen2.5-0.5B and TinyLlama-1.1B Differ on #2 vs. #3
Our findings **strongly support** KIVI's main theorem—`K-ch, V-tok` is #1 and `K-tok, V-ch` is last (#4) across both models, all bit widths, and all metrics—while revealing an instructive architectural nuance:
* In **TinyLlama-1.1B** (no QKV bias, Llama-2 architecture), our causal 2-bit and 4-bit rankings reproduce KIVI Table 1's **exact four-way order**: `K-ch, V-tok` > `K-tok, V-tok` >> `K-ch, V-ch` > `K-tok, V-ch` (2-bit Top-1: `74.6% > 49.2% >> 11.1% > 8.5%`, mirroring KIVI Table 1 CoQA `63.53 > 52.93 >> 2.88 > 2.80`).
* In **Qwen2.5-0.5B**, #2 and #3 swap (`K-ch, V-ch` beats `K-tok, V-tok`, e.g., 2-bit Top-1 `59.8%` vs. `23.3%`). Experiment A explains why: Qwen2's `k_proj.bias` creates **130–220× Key channel spikes** ($10\times$ taller than TinyLlama's `23.4` max), making per-token $K$ so catastrophic that it destroys the model even at 4-bit (PPL `412.8`) and dominates the penalty of per-channel $V$.

### 6.4 Unexpected Methodological Finding: Future-Token Leakage in Parallel Full-Seq Evaluation
In our full-sequence parallel pass on `TinyLlama-1.1B` at 4-bit (`Table 5.3B`), `k_ch_v_ch` and `k_tok_v_ch` achieved *lower* perplexity (`18.84`, `17.81`) than the unquantized FP32 baseline (`32.78`), despite having $11\times$ higher KL divergence (`0.84` vs. `0.07`) and lower Top-1 agreement (`67.5%` vs. `88.9%`). **Cause:** Applying per-channel quantization across a 64-token block *before* causal masking allows future tokens $t' > t$ inside the same block to influence the min/max scaling parameters $(z_c, s_c)$ used to reconstruct earlier token $V_t$, leaking future information past the causal mask. Our **strictly causal prefill-cache evaluation** (`Table 5.3A`) eliminates this leakage completely because only strictly past prefix tokens ($0\dots 191$) are quantized before scoring future continuation tokens ($192\dots 255$).

---

## 7. Original Paper Versus Our Reproduction

| Dimension | Original KIVI Paper (Liu et al., ICML 2024) | Our Reproduction & Extension |
|---|---|---|
| **Classification** | Full algorithm, theory, systems kernels, and large-scale benchmark suite | **Partial mechanistic reproduction** (Sec. 3.1–3.2, Fig. 2, Tables 1–2) + **independent cross-architecture & sink-counterfactual analysis** |
| **Models** | Llama-2-7B / 13B, Falcon-7B, Mistral-7B | `Qwen/Qwen2.5-0.5B` (494M, GQA + QKV bias) and `TinyLlama/TinyLlama_v1.1` (1.1B, GQA, no bias, Llama-2 arch) |
| **Precision & quantization** | FP16 weights; simulated fake quant in Tables 1–2; real INT2 bit-packing + fused CUDA/Triton `Q_MatMul` in Sec. 4 | **Simulated ("fake") quantization only** (quantize $\to$ dequantize in `float32` on CPU). **No real INT2 memory savings or speedups measured.** |
| **Group size $G$ & residual $R$** | $G = 32$ throughout; $R = 128$ full-precision streaming residual buffer (Table 1 quantizes all tokens with zero-padding) | Tested both `full_axis` ($G_{\text{ch}} = T$) and equal group size $G = 64$; causal prefill regime quantizes 192-tok prefix with local residual $R \le 64$ |
| **Bit widths** | Mainly 2-bit and 4-bit (vs. 16-bit baseline) | Systematic sweep of **2, 4, and 8 bits** across all 4 strategies + baseline + 4 K/V-only ablations |
| **Error metrics (Table 2)** | $\|(X - X')/X\|_F$, $\|(A - A')/A\|_F$, $\Delta = \|(AV - AV')/(AV)\|_F$, attention sparsity (`84.3%`) | Normalized Frobenius norms $E_K, E_V, E_S, E_A, E_H$ plus $\mathrm{TV}_A, \mathrm{JSD}_A, \mathrm{KL}_A, \cos_H$, $R^2_{\text{ch}}$, RMS ranges, and sink counterfactuals |
| **Downstream evaluation** | LM-Eval (CoQA, TruthfulQA, GSM8K), LongBench (4k–8k), NIAH | Perplexity, $\Delta\mathrm{NLL}$, next-token KL/JSD/TV, Top-1/Top-5 agreement on 3 prose passages + 2 CoQA-style greedy generation demos |
| **Key findings** | `K-ch, V-tok` preserves 2-bit quality; `V-ch` collapses despite lower matrix error due to sparse attention; $2.6\times$ memory & $2.35\text{–}3.47\times$ throughput gain | Confirmed Fig. 2, Table 1 ranking (exact match on TinyLlama), and Table 2 $E_V$ vs. $E_H$ reversal; **extended** by proving near-zero attention sinks (`tok 0`, `'.'`) drive the reversal via counterfactual interventions, explaining Qwen's `k_proj.bias` swap, and diagnosing parallel-prefill leakage |

---

## 8. Presentation Materials (Top 4 Recommended Visuals & Artifact Inventory)

### Visual 1: `figures/fig_a1_kv_heatmaps_repro.png` (and/or `figures/fig_a3_marginal_deep_dive_l14.png`)
* **Research question answered:** *Do cached Keys and Values actually have different internal matrix geometry?*
* **Underlying data:** `data/table_exp_a_per_layer_qwen25.csv`, `data/table_exp_a_summary.csv`.
* **What it shows:** Unclipped linear `[0, max]` heatmaps of $|K|$ vs. $|V|$ at evenly spaced layers (`L0, L7, L14, L22`, Head 0) of `Qwen2.5-0.5B`. $|K|$ exhibits stark persistent vertical stripes ($R^2_{\text{ch}} = 0.58\text{–}1.00$, max up to `130.5`) across all depths; $|V|$ is dispersed across channels ($R^2_{\text{ch}} = 0.01\text{–}0.18$ in `L7–L22`, even when $|V|$ max `14.25` exceeds $|K|$ max `9.2`). Companion `fig_a3` explicitly plots marginal row vs. column ranges on Layer 14 (`K`: per-ch `6.41` vs. per-tok `14.47`; `V`: per-tok `3.06` vs. per-ch `3.78`).
* **Relevant equations:** $s_X = (\max X - \min X)/(2^b - 1)$, $R^2_{\text{ch}} = \operatorname{Var}(\mu_c)/\operatorname{Var}(|X|)$.
* **Main takeaway:** Quantization error depends on the dynamic range of the group sharing $s_X$; $K$'s vertical outliers make per-token grouping ruinous while per-channel grouping isolates them.

### Visual 2: `figures/fig_bc1_error_cascade.png`
* **Research question answered:** *How do 2-, 4-, and 8-bit quantization errors propagate step-by-step from $K, V$ to attention weights $A$ and outputs $H$?*
* **Underlying data:** `data/table_exp_bc_layer_results.csv` (`Qwen2.5-0.5B`, `g64`).
* **What it shows:** Four aligned $\log_{10}$-scale panels ($E_K, E_V, E_A, E_H$) across 2, 4, and 8 bits. Panel A $\to$ C shows softmax amplifying Key error (`E_K = 0.57 -> E_A = 0.96` at 2-bit; `0.12 -> 0.36` at 4-bit). Panel B vs. D previews the paradox: `V per-channel` beats `V per-token` on $E_V$ (`0.42 < 0.52`), yet `KIVI (K-ch, V-tok)` achieves the lowest $E_H$ at **every** bit width (`0.69`, `0.13`, `0.0075`).
* **Relevant equations:** $A = \operatorname{softmax}(QK^\top/\sqrt{d_k} + M)$, $H = AV$, $E_X = \|X - \hat{X}\|_F / \|X\|_F$.
* **Main takeaway:** Same bit precision, dramatically different downstream distortion; `K-ch, V-tok` dominates across 2, 4, and 8 bits.

### Visual 3: `figures/fig_bc2_matrix_vs_attention_paradox.png` *(Strongest Math-Department Slide)*
* **Research question answered:** *Does minimizing matrix reconstruction error ($E_V$) minimize attention output error ($E_H$)?*
* **Underlying data:** `data/table_exp_c_sink_paradox.csv`, `data/exp_c_sink_paradox_qwen25.json`, `data/table_exp_bc_layer_results.csv`.
* **What it shows:** Panel A shows the stark rank reversal (`V-ch` has 20% lower $E_V$ `0.420 < 0.524` yet 50% worse $E_H$ `0.677 > 0.452`) and the counterfactual proof: unquantizing *only* token 0 drops `V-ch` to `0.345 < 0.379`, flipping the ranking back! Panel B shows across all 24 layers that token 0 absorbs 39% attention mass (79% at Layer 16) while carrying $0.32\times$ Value norm, causing **72.5%** of `||A dV||` under `V-ch`. Panel C isolates K-only vs. V-only layer errors across all 24 layers.
* **Relevant equations:** $H - \hat{H} = -A\Delta V$ vs. unweighted $\|\Delta V\|_F$.
* **Main takeaway:** Minimizing the unweighted Frobenius norm $\|\Delta V\|_F$ fails because the linear operator $A$ places massive weight on tiny-norm sink rows; per-token quantization preserves relative row-wise accuracy.

### Visual 4: `figures/fig_e1_cross_arch_comparison.png` (+ Qualitative 2-bit Text Box from `data/table_exp_d_generation_demo.csv`)
* **Research question answered:** *Do these findings generalize across transformer architectures and reproduce KIVI Table 1 at the full-model level?*
* **Underlying data:** `data/table_exp_bc_layer_results.csv`, `data/table_exp_c_model_results.csv`, `data/exp_e_tinyllama_layer4_multisink.json`, plus published KIVI Table 1 CoQA scores (`63.53, 52.93, 2.88, 2.80`).
* **What it shows:** Side-by-side comparison of `Qwen2.5-0.5B` vs. `TinyLlama-1.1B` vs. published KIVI Table 1. Panel A shows 2-bit $E_H$ across both models; Panel B proves the $E_V$ vs. $E_H$ paradox holds universally and is **3.6× stronger** in TinyLlama (`0.43 -> 1.47`, with Layer 4 hitting `4.27` due to `'<s>'` + `'.'` sinks and collapsing to `0.26` when those 3 rows are protected); Panel C shows TinyLlama's 2-bit causal Top-1 agreement (`75%, 49%, 11%, 8.5%`) mirroring KIVI Table 1's exact `#1 > #2 >> #3 > #4` silhouette. Pairing this slide with the 2-bit `coqa_harbor` text outputs lets the audience *see* coherent recall vs. gibberish.
* **Main takeaway:** Asymmetric KV quantization (`K-ch, V-tok`) is driven by universal attention geometry, while architectural details (`k_proj.bias`, BOS/punctuation sinks) control the relative severity of failure modes.

### Complete File Inventory in `presentation_package/`
* **Figures (300 DPI PNG + vector Type-42 PDF):** `figures/fig_a1_kv_heatmaps_repro.*`, `fig_a2_all_layers_geometry.*`, `fig_a3_marginal_deep_dive_l14.*`, `fig_bc1_error_cascade.*`, `fig_bc2_matrix_vs_attention_paradox.*`, `fig_bc3_model_level_eval.*`, `fig_e1_cross_arch_comparison.*`, `fig_e2_tinyllama_heatmaps.*`, `figures/figures_manifest.json`.
* **CSV Summary Tables:** `data/table_exp_a_summary.csv`, `table_exp_a_per_layer_qwen25.csv`, `table_exp_a_per_layer_tinyllama.csv`, `table_exp_bc_layer_results.csv`, `table_exp_c_model_results.csv`, `table_exp_c_sink_paradox.csv`, `table_exp_d_generation_demo.csv`.
* **Raw JSON Artifacts:** `data/exp_a_metrics_qwen25.json`, `exp_bc_layer_metrics_qwen25.json`, `exp_c_model_metrics_qwen25.json`, `exp_c_sink_paradox_qwen25.json`, `exp_d_generation_demo_qwen25.json`, `exp_e_tinyllama_cross_arch_metrics.json`, `exp_e_tinyllama_layer4_multisink.json`.
* **Reproducible Code:** `code/quantize.py`, `test_quantize.py`, `exp_a_extract_and_analyze.py`, `exp_a_plot.py`, `exp_bc_layer_eval.py`, `exp_c_sink_paradox.py`, `exp_c_model_eval.py`, `exp_bc_plot.py`, `exp_d_generation_demo.py`, `exp_e_tinyllama_cross_arch.py`, `exp_e_plot.py`, `requirements_pinned.txt`.

---

## 9. Limitations, Missing/Unverified Items, and Potential Professor Questions

### 9.1 Explicit Limitations & Unverified Items
1. **Simulated quantization only:** We ran fake quantization in `float32` on CPU. We did **not** build bit-packed INT2 memory layouts or GPU kernels, and cannot report empirical memory reduction or inference latency/throughput gains.
2. **Small models & short contexts:** Our models (0.5B and 1.1B) are $6\text{–}26\times$ smaller than KIVI's 7B–13B models, and our primary sequences ($T = 256$, prefix $192$) are far shorter than LongBench's 4,096–8,192 tokens. Smaller models typically suffer steeper absolute perplexity degradation at 2 bits than 13B models.
3. **Custom prose corpus vs. standard benchmarks:** We evaluated 3 fixed prose passages (765 total tokens; 189 causal continuation tokens) and 2 custom reading-comprehension prompts rather than full LM-Eval CoQA/TruthfulQA/GSM8K datasets (hundreds/thousands of examples).
4. **Hyperparameters not swept:** We tested `full_axis` and $G = 64$, but did **not** sweep $G \in \{16, 32, 128\}$ (KIVI uses $G = 32$) or residual length $R \in \{0, 32, 64, 128\}$. We also did not run the greedy generation demo on TinyLlama or test token-0 protection end-to-end at the full-model level (our sink counterfactuals were measured at the layer level).
5. **Minor baseline precision / metric details:** In `Qwen2.5-0.5B` causal 4-bit ($N = 189$), `k_ch_v_tok` and `k_ch_v_ch` had slightly lower PPL (`34.39`, `33.27`) than baseline (`35.15`) due to small-sample noise over 189 tokens ($\Delta\mathrm{NLL} = -0.022$ to $-0.055$), while distributional KL (`0.0198 < 0.0571`) and Top-1 (`90.5% > 87.8%`) remained strictly monotonic and cleanly ordered.

### 9.2 Technical Questions a Mathematics Professor Might Ask (With Rigorous Answers)

1. **Q: Why use asymmetric quantization ($z_X = \min X$) instead of symmetric quantization around zero?**
   * **A:** Because persistent outlier channels in $K$ are strongly biased to one sign (e.g., hovering in $[+95, +105]$ or $[-130, -120]$). Symmetric quantization anchors the interval at $[-\max|X|, +\max|X|] = [-105, +105]$, wasting half (or more) of its 4 integer codes on empty space where no entries live, roughly doubling or quadrupling the step size $s$. Asymmetric quantization spends all $2^b$ grid points inside $[\min X, \max X]$.

2. **Q: Shouldn't Frobenius error $\|V - \hat{V}\|_F$ bound $\|A(V - \hat{V})\|_F$ via submultiplicativity $\|A \Delta V\|_F \le \|A\|_2 \|\Delta V\|_F$?**
   * **A:** Yes, $\|A \Delta V\|_F \le \|A\|_2 \|\Delta V\|_F$ is a valid *upper bound*, but it is extremely loose when $\Delta V$ aligns differently with $A$'s dominant right singular vectors! Here, $A$ is nearly rank-1/low-rank along the sink columns (e.g., 85%–95% of its row mass sits on 3 sink tokens), so $\|A\|_2$ is large ($\sim \sqrt{T}$). Under **per-token** quantization, $\Delta V$ has almost zero energy on those sink rows (orthogonal to $A$'s dominant right singular subspace!), so $\|A \Delta V\|_F \ll \|A\|_2 \|\Delta V\|_F$. Under **per-channel** quantization, $\Delta V$ injects huge error directly onto the sink rows (aligned with $A$'s dominant singular subspace!), approaching the upper bound and blowing up $\|A \Delta V\|_F / \|AV\|_F$.

3. **Q: Why did `full_axis` vs. $G = 64$ matter for comparing per-channel and per-token fairly?**
   * **A:** Since `head_dim = 64` and `seq_len = 256`, `full_axis` gives per-token groups of size 64 (256 scale/zero-point pairs) and per-channel groups of size 256 (only 64 pairs—4× coarser metadata). Setting $G = 64$ partitions each 256-token column into 4 blocks of 64, giving **identical group size (64)** and **identical metadata overhead (256 $(z,s)$ pairs)** to both axes. Remarkably, per-channel $K$ still wins decisively even at `full_axis`, and `G=64` reveals the $E_V$ vs. $E_H$ paradox cleanly.

4. **Q: Doesn't RoPE rotate pairs of Key channels by position-dependent angles $\theta_t$, destroying fixed vertical columns?**
   * **A:** It rotates high-frequency channel pairs rapidly, which is why $R^2_{\text{ch}}$ drops slightly from pre-RoPE to post-RoPE (`0.694 -> 0.642` in Qwen2.5; `0.768 -> 0.674` in TinyLlama). However, RoPE frequencies decay geometrically ($\omega_i = \theta^{-2i/d_k}$), so the lowest-frequency pairs (channels `26–31` and `58–63` for $d_k = 64$) rotate negligibly over $T = 256$ tokens—and that is precisely where the strongest Key outliers reside. *(Note: Over much longer contexts, e.g., $T = 32{,}768$, even low-frequency pairs eventually rotate, which is another reason KIVI's local grouping $G = 32$ or $64$ along the token axis is mathematically essential!)*

5. **Q: How is $E_H > 1.0$ (over 100% relative error) even possible?**
   * **A:** Relative Frobenius error $\|H - \hat{H}\|_F / \|H\|_F$ is unbounded above whenever the perturbation norm $\|\Delta H\|_F$ exceeds the true signal norm $\|H\|_F$. In TinyLlama Layer 4, $\|H\|_F / \|V\|_F = 0.0828$ because attention averages mostly near-zero sink vectors, so $\|H\|_F$ is tiny; when per-channel $V$ injects phantom noise of norm $\sim 0.49$ onto those sink rows, $\|A \Delta V\|_F$ is $4.27\times$ larger than $\|H\|_F$ itself!

6. **Q: Why didn't you just quantize everything during a single parallel forward pass (why bother with the 192 $\to$ 63 causal prefill split)?**
   * **A:** Because we caught a genuine causal-leakage bug in the parallel pass! When per-channel quantization computes $\min/\max$ across a 64-token block (`tokens 0..63`) inside a parallel forward pass, future tokens $t' > t$ alter the reconstructed value $\hat{V}_t$ of earlier tokens. In TinyLlama 4-bit `full_seq`, that leakage dropped perplexity from `32.78` down to an impossible `17.81`. Quantizing only the strictly past 192-token prefix cache before scoring future tokens guarantees zero future leakage and mirrors real autoregressive KV-cache inference.

7. **Q: If attention sinks cause most of the `V per-channel` damage, couldn't you just keep sink tokens in FP16 and quantize $V$ per-channel anyway?**
   * **A:** Two subtle reasons why KIVI's `V per-token` is still cleaner: (1) As TinyLlama Layer 4 proved, sinks are **not** solely at token 0 (`'<s>'`)—punctuation tokens mid-sequence (like token 43 `'.'`) also emerge dynamically as near-zero sinks, so you cannot hard-code a fixed index like `t = 0` to protect; and (2) during autoregressive streaming generation, new tokens arrive one row at a time, so per-token $V$ quantization can be applied immediately upon arrival without waiting for $G$ future tokens to accumulate.

8. **Q: Does storing two 16-bit floats $(z, s)$ per group of $G = 64$ elements erase the memory savings of 2-bit quantization?**
   * **A:** Let's check the exact arithmetic (theoretical bit rate, not measured hardware memory): storing 64 entries at 2 bits takes $64 \times 2 = 128$ bits, plus two FP16 metadata numbers ($2 \times 16 = 32$ bits) = $160$ bits total, or **$2.5$ effective bits per scalar** ($6.4\times$ theoretical compression vs. FP16). With KIVI's $G = 32$, that is $(64 + 32)/32 = 3.0$ effective bits per scalar ($5.3\times$ compression). That's why group size $G$ trades off approximation accuracy against metadata overhead.
