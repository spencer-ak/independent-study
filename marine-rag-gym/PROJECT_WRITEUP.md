# An offline marine search assistant before reinforcement learning

I built and evaluated a small environment for a local maritime document assistant. Given a boating question, the agent searches a fixed corpus, returns a short answer with a passage citation, or abstains when the information is missing. The practical goal is an assistant that can retrieve documented port facts without internet access. [MarineChat](https://www.mdpi.com/1424-8220/26/5/1590) motivated this application; my experiment adds explicit actions and checkable rewards to a narrow subset of its [released data](https://github.com/Nicogs43/ChatBot-RAG-CPU).

The release contains 25 reference questions, but its published retrieved contexts yield only ten unique passages. I created five checked smoke cases: four factual questions and one missing-information question. These concern a historical document snapshot, not current navigation conditions. They are development examples, not an independent benchmark or a training dataset. Generated model answers are excluded from the search corpus.

The reward is checkable because each answerable case has accepted short-answer aliases and an annotated supporting passage. A valid final action earns +1 only when its normalized answer matches an alias and its citations identify supporting passages retrieved during that episode. Correct abstention on the missing-information case also earns +1. Search costs 0.01, malformed actions cost 0.10, and episodes stop after four actions. Reference labels stay outside model observations. This scorer checks a constrained answer contract; it cannot judge arbitrary explanations, and unlisted equivalent phrasing can be rejected.

I compared Qwen3-1.7B in FP16 with the existing Q4_K_M model derived from that FP16 file. Both used llama.cpp on an Apple M4 Mac with 24 GiB memory, the same prompt, temperature zero, three retrieved passages per search, and identical action limits. Two passes reversed model order: FP16/Q4, then Q4/FP16. Each model executed ten episodes covering the same five unique questions twice.

| Model | File GB | Success, pass 1 | Success, pass 2 | Mean return | Median episode seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 4.070 | 2/5 | 2/5 | 0.368 | 6.799 |
| Q4_K_M | 1.282 | 1/5 | 1/5 | 0.076 | 6.931 |

These are observed results from all twenty episodes. GB denotes decimal file size, not RAM consumption. Timings include the episode requests and retrieval, exclude model loading, and reflect a serial run with server prefix reuse. Repeated questions are not independent observations, so these timings and success counts are descriptive.

For a concrete numerical example, FP16 answered the Imperia question correctly after three searches: return = 1 − 3 × 0.01 = **0.97**. One search would have earned 0.99. Q4 reduced model-file size by **68.5%**, but this run did not show faster median episode completion.

Three annotated outputs below are verbatim final actions from the first pass, selected to illustrate distinct behaviors. Full interaction traces accompany the results.

1. **FP16, Imperia VHF channels:**

   ```json
   {"type":"answer","answer":"12 and 16","citations":["passage-b64e84acbd49"]}
   ```

   The answer matches the checked source and cites retrieved support. It succeeds, although repeated searches reduce its return to 0.97.

2. **Q4, Golfo Marconi entrance:**

   ```json
   {"type":"answer","answer":"Punta di Portofino and Chiavari","citations":["id":"passage-cd21a19db194"]}
   ```

   The factual value is correct and evidence was available, but the citation syntax is invalid JSON. The final action earns −0.10; three preceding searches make the episode return −0.13. This is a formatting failure, not a wrong factual value.

3. **Q4, missing 2026 Imperia diesel price:**

   ```json
   {"type":"abstain"}
   ```

   The snapshot lacks that price. After one search, appropriate abstention earns a total return of 0.99.

**RL did not run. No model weights or adapters were updated.** Fifteen software tests passed, while actual model inference exposed repeated searching and ten invalid Q4 actions versus zero for FP16. Q4's only successful case was the missing-price question. These results establish a baseline and a control problem, not an improvement from training.

My next experiment will test clearer action prompting and constrained output formatting on development cases to separate interface problems from factual limitations. Before RL, I will expand the reviewed corpus and split new questions by port or source section. I then want to compare frozen Q4, a supervised adapter, and an RL adapter using the same held-out scorer. The hypothesis is that rewarding supported answers and penalizing wasted search will improve task completion; that improvement remains untested.
