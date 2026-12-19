# Independent study · Fall 2026

**Spencer Kline · CS 491-I**

How much can we compress a model before its decisions change? This study starts with a neural network small enough to calculate by hand, then explores quantization in language models, attention caches and reinforcement learning policies.

## Presentations

Start with the [final interactive presentation](presentations/transformer-lesson/Transformers.html) and [speaker notes](presentations/transformer-lesson/Transformers_Speaker_Notes.pdf). Download the HTML file and open it in a browser to use the slides and appendix.

| Topic | Materials |
| --- | --- |
| Inference engineering | [Slides](presentations/inference-engineering-notes.pptx) · [Handwritten notes](notes/inference-engineering.pdf) |
| Neural networks by hand | [Slides](presentations/neural-networks-by-hand.pptx) · [Lesson](presentations/cartesian-presentation/Neural_Networks_Lesson.html) · [Source](presentations/cartesian-presentation/Neural_Networks_Source.md) |
| Fast KV compaction via Attention Matching | [Slides](presentations/attention-matching/attention-matching-talk.pptx) · [Board guide](presentations/attention-matching/attention-matching-board-guide.pdf) |
| Qwen3 tool calling at two precisions | [Slides](quantization-pilot/presentation/quantization-pilot-meeting-equations.pptx) · [PDF](quantization-pilot/presentation/quantization-pilot-meeting-equations.pdf) |
| Pendulum control and low-rank adaptation | [Slides](pendulum-rl/presentation/output/pendulum-rl-and-qlora.pptx) |
| Advisor discussion | [Slides](presentations/advisor-meeting/Independent%20Study%20Advisor%20Discussion%20-%20Expanded.pptx) |
| Inference, reinforcement learning and maritime applications | [Overview talk](presentations/cartesian-presentation/index.html) · [Script for slides 3–17](presentations/cartesian-presentation/script.md) |

Keep the overview talk beside `serret-fig2.png` when opening it locally. The [study notebook](notes/independent-study.pdf), [quantization exercise](notes/HAND_NN_EXERCISE.txt) and [answer key](notes/HAND_NN_ANSWER_KEY.txt) accompany the lessons.

## Code and results

| Project | What to look for |
| --- | --- |
| [Neural network tutorial](neural-network-article/) | A four-pixel classifier, worked gradients and [article](neural-network-article/_posts/2026-10-18-neural-network-by-hand.md). |
| [Qwen3 quantization pilot](quantization-pilot/) | FP16 and Q4_K_M tool calls on 20 paired cases. [Results](quantization-pilot/results.csv) · [Responses](quantization-pilot/case-comparisons.json) |
| [KIVI reproduction](kivi-repro/) | Key and value quantization across Qwen2.5 and TinyLlama. [Technical report](kivi-repro/KIVI_REPRODUCTION_TECHNICAL_REPORT.md) · [Figures](kivi-repro/figures/) · [Data](kivi-repro/data/) |
| [Marine RAG Gym](marine-rag-gym/) | Retrieval and citations on a fixed maritime corpus. [Baseline evaluation](marine-rag-gym/PROJECT_WRITEUP.md) |
| [CartPole PPO](cartpole-ppo/) | [Learning from scratch](cartpole-ppo/results/2026-11-05-25000-seed42/RESULTS.md) and [policy quantization](cartpole-ppo/results/2026-11-05-quantization-rl/PROJECT_WRITEUP.md). |
| [Pendulum SAC](pendulum-rl/) | Quantization-aware training and an NF4/LoRA pilot. [Report](pendulum-rl/results/2026-11-05-sac-quantization/PROJECT_WRITEUP.md) · [Results](pendulum-rl/results/2026-11-05-sac-quantization/RESULTS.md) |

[Supporting experiments](research/) cover initial policy selection and a seeding patch for gym-sailing.

## Running the projects

Use the setup instructions in each project folder. This archive includes the completed evaluations, trained control policies and packed actors. Repeating the full training audits requires regenerating intermediate checkpoints in a fresh run. Language model weights, the external benchmark checkout and local rendering tools are separate downloads. Some plotting and slide-generation scripts retain paths from the original Mac setup.
