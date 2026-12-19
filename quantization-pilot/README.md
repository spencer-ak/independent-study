# Qwen3-1.7B quantization pilot

Completed on 2026-10-20 on an Apple M4 Mac with 24 GiB unified memory. This is a 20-case convenience pilot, not an official overall BFCL leaderboard result or an AI-safety evaluation.

## Observed results

| Metric | FP16 | Locally derived Q4_K_M |
|---|---:|---:|
| Correct cases | 19/20 | 18/20 |
| Simple Python | 10/10 | 9/10 |
| Parallel calls | 4/5 | 4/5 |
| Irrelevant tools | 5/5 | 5/5 |
| GGUF file bytes | 4,069,679,200 | 1,282,439,264 |
| Median request latency, seconds | 2.372154 | 1.073554 |
| Total generated tokens | 1,490 | 1,595 |
| Maximum sampled server RSS, bytes | 4,844,109,824 | 2,462,285,824 |

RSS was sampled with `ps` every 0.5 seconds across model loading, an unscored warmup, and generation. It is not peak GPU VRAM or total machine memory. Request latency is the BFCL HTTP completion-call measurement, not pure GPU kernel time. FP16 ran first, then Q4, with one pass each. Timing differences are descriptive, not a statistically established speedup.

Paired outcomes: 18 both correct, one both incorrect, one FP16-only correct, zero Q4-only correct. All 20 IDs were present exactly once per variant. Input prompts and input token counts matched across variants.

### Concrete failures

- `simple_python_1`: FP16 proposed `math.factorial(number=5)`. Q4 proposed the wrong function/argument structure, `math(factorial=5)`. The official checker reported `simple_function_checker:wrong_func_name` for Q4.
- `parallel_2`: both variants proposed the copper resistance calculation but omitted the requested aluminum calculation. The official checker reported the wrong number of functions.
- All ten irrelevant-tool responses (five per variant) were manually inspected: they answered in prose/math rather than emitting malformed tool-call blocks. The official irrelevance checker itself tests absence of a decoded call; it is not a general response-quality grader.

## What was executed

1. Created `.venv` with Python 3.11.15 and an editable BFCL checkout pinned to `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`. Installed transformers 4.57.6 without vLLM or SGLang.
2. Installed Homebrew llama.cpp 0.6.0_1 (build 11429, commit d81235049). Downloaded the pinned FP16 GGUF and verified its SHA-256. Generated Q4_K_M locally from that exact FP16 file with `llama-quantize`; no fine-tuning or calibration dataset was used.
3. Patched only the final generation prefix in BFCL's `qwen_fc.py` to append the official empty thinking block. BFCL renders its own prompt and uses `/v1/completions`; server chat-template settings do not control this path. The official checker was not modified.
4. Froze `simple_python_0`–`simple_python_9`, `parallel_0`–`parallel_4`, and `irrelevance_0`–`irrelevance_4` before inference.
5. Started each model on localhost port 1053, verified `/health`, and sent one identical unscored warmup completion.
6. Generated and officially scored the FP16 responses with partial evaluation.
7. Stopped the owned server, repeated the same protocol with Q4, and stopped that server after generation.
8. Verified IDs, denominators, scorer accounting, and identical input logs; extracted paired correctness, per-request latency, token counts, file hashes, and sampled process memory.

Both variants used an 8192-token context, one server slot, one BFCL request thread, temperature 0, seed 1, full GPU offload requested via `--gpu-layers 99`, and disabled prompt caching. Device placement was not separately traced at the default log verbosity. The BFCL handler requests up to 4096 output tokens. Proposed calls were graded; no real-world tools or paid model APIs were connected.

## Artifacts

- `summary.json`: machine-readable measurements, protocol, paired outcomes, limitations.
- `results.csv`: compact comparison table.
- `case-comparisons.json`: all 20 paired responses, per-case metrics, and official failure details.
- `runs/{fp16,q4}/result/`: original BFCL responses, token counts, latency, and input logs.
- `runs/{fp16,q4}/score/`: official category scores and failure records.
- `runs/{fp16,q4}/run.json` and `memory-samples.csv` record the completed runs.
- `environment.txt`, `benchmark-commit.txt`, `llama-version.txt`, `generation-adapter.patch` and `hardware.json` document the setup.
- [Pilot code](scripts/run_pilot.py) and [verification record](verification.json)
- [Final slides](presentation/quantization-pilot-meeting-equations.pptx) and [PDF](presentation/quantization-pilot-meeting-equations.pdf), with the presentation generator alongside them.

The added numerical examples use chosen values with scale `s = 0.5` and offset `m = -2`. They illustrate affine quantization; they are not extracted Qwen weights or an exact implementation of Q4_K's scale-fitting procedure. The error tables consistently use **original minus reconstructed**. The experiment still compares FP16 with Q4_K_M, not symmetric with asymmetric quantization.

## Reproduction

The original machine setup is recorded in `environment.txt`. Recreating it requires the pinned BFCL checkout with the generation patch, the Qwen tokenizer, llama.cpp and both GGUF files in `models/`. Even analysis-only mode reads both files to verify sizes and hashes. The measurements and scores can be inspected directly without that setup.

The original command was

```sh
.venv/bin/python scripts/run_pilot.py
```

Completed raw run directories are protected against reuse. A new inference pass needs a fresh `--output-root`. Existing canonical analysis files are also protected; `--replace-analysis` explicitly permits replacing them. Archive the existing summaries and deck before using that option for a new experiment.

To recompute the existing analysis without any model inference:

```sh
.venv/bin/python scripts/run_pilot.py --analyze-only --replace-analysis
```

To rebuild the final 15-slide presentation from real saved results:

```sh
/bin/bash presentation/run-presentation.sh
```

The presentation launcher uses the existing local Codex presentation runtime; its absolute runtime paths are recorded in the launcher. The launcher requires those local dependencies and paths.

## Setup deviations and provenance limits

- `qwen-agent` imported an undeclared `soundfile` dependency; `soundfile==0.14.0` was installed.
- A non-hidden `.pth` file was added to ensure Python loaded the editable BFCL checkout. Full details are in `environment.txt`.
- The pinned BFCL CLI's version subcommand queries the wrong distribution name; generation/evaluation work and the source commit is recorded instead.
- Homebrew supplied 0.6.0_1, not the newer release described by upstream web documentation. Actual binary/version and flags were recorded and used consistently.
- An initial `llama-gguf ... r` attempt was the wrong utility for generic validation; the failed setup attempt is omitted here. `llama-gguf-hash` then read both payloads successfully, and both actual model-server runs succeeded.
- The exact GGUF revision and file hash are known. Its metadata does not identify the exact upstream Hugging Face source revision used to convert the original FP16 file. The Q4 ancestry is exact because it was produced locally from the verified FP16 file.
- Q4_K_M is mixed/block quantization, not exactly four bits for every parameter.

## Interpretation and next step

In this run, Q4 used less storage and sampled process memory, returned requests faster, and made one additional tool-call error. Twenty public, first-index cases and one timing pass cannot establish general quality retention, rare-failure rates, safety, or statistical superiority. Benchmark training contamination is unknown.

Next: freeze a larger stratified subset, repeat timings with reversed/counterbalanced run order, and inspect failure types. Add Q8 or a narrowly defined authorization-boundary evaluation only after that baseline is stable.

## Primary sources

- BFCL: https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard
- FP16 artifact: https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/tree/daeb8e2d528a760970442092f6bf1e55c3b659eb
- Model/tokenizer: https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
- Quantization: https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize
- Local serving: https://github.com/ggml-org/llama.cpp/tree/master/tools/server
