# Marine RAG Gym prototype

A small maritime search environment based on the released MarineChat data, with a RAG-Gym adapter and Search-R1 dataset exports. An agent searches local passages, answers with a passage citation, or reports missing information. The initial cases check software behavior against a fixed document snapshot; they do not provide current navigation guidance.

The completed baseline is documented in the [705-word project write-up](PROJECT_WRITEUP.md), with a [results table](results/baseline-2026-11-04-retry/results-table.md) and [three annotated model outputs](results/baseline-2026-11-04-retry/annotated-outputs.md). The [run guide](RUN_PROJECT.md) explains the commands. This is frozen-model evaluation; RL did not run.

The prototype runs from this checkout with Python 3.11 or newer and the standard library. The evaluation runner connects a frozen local model; RL training requires a separate trainer. It follows RAG-Gym's structured `reset` and `step` pattern rather than Gymnasium's numerical observation spaces.

## Run the demonstration

From this directory, using Python 3.11 or newer:

```sh
python -m marine_rag_gym.prepare
python -m marine_rag_gym.demo
python -m unittest discover -s tests -v
```

The demo is a scripted search followed by a known correct answer. It saves its transcript to `examples/scripted-demo.json`. It demonstrates environment interaction and reward accounting; it is not a model evaluation or evidence of learning.

## Run a real model in the gym

The local evaluation runner starts the existing llama.cpp server, lets the model choose actions, records each interaction and reward, then stops only the server it started. Place the model files described in the [quantization pilot](../quantization-pilot/) in `../quantization-pilot/models/` before running model evaluation. It does not update weights or perform RL training.

First change to this project directory:

```sh
cd marine-rag-gym
```

For a first run, evaluate only Q4 on all five smoke cases:

```sh
python -m marine_rag_gym.evaluate --variants q4 --rounds 1 --output-root results/my-first-q4-run
```

For the full FP16/Q4 comparison, run two passes with reversed variant order:

```sh
python -m marine_rag_gym.evaluate --rounds 2 --output-root results/my-model-comparison
```

Choose a fresh output directory each time. Existing results are never overwritten. The default paths use the installed server at `/opt/homebrew/bin/llama-server` and the two Qwen3-1.7B GGUF files from the quantization pilot. Together the model files occupy about 5.35 GB. If iCloud has evicted them, macOS must restore their contents before inference; allow roughly 7 GB of free disk space. A filename in Finder does not guarantee that its contents are available locally.

Read `summary.json` for aggregate measurements and `episodes.csv` for each case. The round folders contain raw outputs, exact prompts, token usage, rewards and server logs. `protocol.json` records settings and asset hashes. The five cases repeat across rounds, so ten episodes per model do not mean ten independent questions. Timings exclude model loading and remain descriptive.

## Available data

| Material | Count | Role |
| --- | --- | --- |
| Released MarineChat questions and reference answers | 25 | Development and replication references requiring evidence review |
| Released questions with retrieved contexts | 12 | Source for the initial search corpus |
| Unique retrieved passages | 10 | Small, partial corpus; not the full pilot book |
| Additional narrow cases checked against those passages | 5 | Four answerable cases and one missing-information case for smoke testing |
| Independent training or held-out evaluation cases | 0 | Must be collected before a training claim |

The corpus contains only the released `contexts` values. Generated model `answer` values and reference answers are excluded from the search index. All five checked cases are marked `split: smoke` and `training_eligible: false`. The original 25 remain unreviewed development references. Their stored candidate passage IDs describe published retrieval results, not verified evidence.

There are visible data-quality issues: for example, the context associated with the Alassio question contains descriptions of other ports. Several chunks concatenate unrelated sections. The checked cases therefore use explicit source quotations and narrowly scoped questions. Source dates are not established, and the missing-information case refers only to the ten-passage snapshot.

`data/manifest.json` records the upstream commit, source URLs, SHA-256 hashes and corpus limitations. `prepare` verifies the original source files and rebuilds the derived JSONL files offline. The original MIT license is preserved in `data/source/LICENSE`.

## Environment interface

```python
from marine_rag_gym import LocalRetriever, MarineRAGEnv, load_jsonl

retriever = LocalRetriever(load_jsonl("data/corpus.jsonl"))
tasks = load_jsonl("data/checked_smoke_tasks.jsonl")
env = MarineRAGEnv(retriever, tasks, max_steps=4)
observation, info = env.reset(seed=1)
observation, reward, terminated, truncated, info = env.step(
    {"type": "search", "query": "Golfo Marconi"}
)
```

Observations contain the question, search results, interaction history and remaining step budget. Reference answers and annotated evidence IDs stay in the scorer. Agent responses must use one of these JSON forms:

```json
{"type": "search", "query": "port name and requested information"}
```

```json
{"type": "answer", "answer": "short factual value", "citations": ["passage-id"]}
```

```json
{"type": "abstain"}
```

Search costs 0.01 reward. A correct short answer earns 1 only when its cited passage was retrieved during that episode and is annotated as supporting that specific answer. Abstention earns 1 only on the checked missing-information case. Invalid actions cost 0.1 and consume a step. The four-step limit prevents endless search. Always abstaining succeeds on only one of the five smoke cases.

The reward uses normalized exact matching over checked answer aliases, not a general factuality judge. It cannot score arbitrary paragraphs or establish that a real-world port fact is up to date. Broader tasks need structured fact annotations or reviewed semantic grading.

## Connect to RAG Gym

[RAG-Gym](https://github.com/RAG-Gym/RAG-Gym) exposes a retrieval backend and a reward callback. The adapter replaces those domain components without installing Wikipedia or changing the training algorithm:

```python
import json
import rag_gym
from marine_rag_gym.integrations import configure_rag_gym

# retriever and tasks are loaded as in the earlier example.
env = rag_gym.make(retriever_name=None, corpus_name=None, max_iter=4, k=3)
state, info = configure_rag_gym(env, retriever, tasks[0])
state, reward, terminated, truncated, info = env.step(
    rag_gym.Action(query="Imperia Harbormaster VHF")
)
# Final Action.answer is a JSON string containing our answer or abstain action.
```

Serialize `state.return_as_json(return_documents=True)` into the model prompt. The adapter uses a private scorer and supplies a placeholder rather than the reference answer in upstream `State.truth`.

The test suite exercises this connection against a pinned copy of RAG-Gym's actual environment, state and action classes. Heavy agent imports are replaced with a minimal test module. This checks the integration seam, not installation of RAG-Gym's full CUDA dependencies or its trainers. The upstream public-domain notice and source hashes are in `tests/upstream_reference/`.

## Connect to Search R1

[Search-R1](https://github.com/PeterGriffinJin/Search-R1) supports custom question-answer data and a separately served local retrieval tool. `prepare` creates:

- `exports/search_r1_corpus.jsonl`, with the expected `id` and `contents` fields.
- `exports/search_r1_smoke.jsonl`, with prompts, reference metadata, and explicit smoke-only flags.

These are data-format adapters. To train with Search-R1, add the marine corpus to its retriever, include stable passage IDs in the returned text, convert the QA rows to the trainer's expected dataset representation, and connect a custom reward that checks citations against retrieved documents. Its default answer-matching reward does not enforce this prototype's evidence rules. The full Search-R1 stack and four-bit adapter training have not been run here.

## Develop a training dataset

Collect the complete chosen sailing document or a clearly bounded set of port documents, record edition/date and source locations, and create factual QA cases with exact supporting passages. Treat the original 25 questions as development references. Separate new training and evaluation cases by port or source section so paraphrases of the same facts do not cross the split.

Add missing-information cases, similar port names, and irrelevant passages. Review numeric units, table extraction and multi-port chunks before enabling a case for rewards. Keep answer coverage, answer correctness and evidence support as separate metrics.

For the quantization study, begin with the same corpus and questions in higher-precision RAG and quantized RAG. Add a quantized model adapted with RL after the environment and dataset work. Also evaluate with correct evidence supplied directly to separate retrieval failures from generation errors. Use the same runtime and quantization format for an immediate before/after RL comparison; evaluate again after any adapter merge or export.

## Sources and attribution

- [MarineChat paper](https://www.mdpi.com/1424-8220/26/5/1590), University of Genoa, Sensors 2026.
- [MarineChat source and released data](https://github.com/Nicogs43/ChatBot-RAG-CPU), MIT. Pinned source details are in `data/manifest.json`.
- [RAG-Gym](https://github.com/RAG-Gym/RAG-Gym), National Library of Medicine public-domain notice. A pinned environment-core copy is retained solely for adapter tests.
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1), Apache-2.0. The exporter follows its documented custom-data schema; no trainer code is copied here.
