# Run the marine project

The environment supplies questions, local search results and rewards. A model chooses actions. Running an episode measures the model; training requires a separate optimizer and trainer. The commands below do not run RL or change model weights.

## Check the environment

Open a terminal and run:

```sh
cd marine-rag-gym
python -m marine_rag_gym.prepare
python -m marine_rag_gym.demo
```

The demo should print `episode_return: 0.99` and `supported_answer`. It is scripted, so this checks the environment rather than the language model. The transcript is saved in `examples/scripted-demo.json`.

Optional software check:

```sh
python -m unittest discover -s tests -v
```

## Evaluate the model

The pilot model files total about 5.35 GB. If Finder shows iCloud download icons, restore the files first and allow about 7 GB of free space. File restoration and model hashing happen before the first episode is printed.

For a first Q4 run:

```sh
python -u -m marine_rag_gym.evaluate --variants q4 --rounds 1 --output-root results/my-first-q4-run
```

For the project comparison:

```sh
python -u -m marine_rag_gym.evaluate --rounds 2 --output-root results/my-model-comparison
```

Use a new output directory for every run. The full command runs FP16 then Q4 in the first pass and Q4 then FP16 in the second. Each pass uses the same five smoke questions. The runner starts and stops its own local llama.cpp server; it uses the installed runtime and the existing Qwen3-1.7B model files.

## Read the evidence

- `summary.json`: successes per pass, mean reward, descriptive timing and model file sizes.
- `episodes.csv`: each individual episode and its outcome.
- `round-1/fp16/` and the other round/model folders: raw model outputs, prompts, retrieved documents, actions, rewards and server logs.
- `protocol.json`: frozen settings and input hashes.

Keep successful answers, wrong answers and invalid JSON in the results. If an answer is semantically correct but rejected by exact matching, annotate that scoring limitation without changing the completed run. Ten executions per model contain only five unique questions; they do not establish general maritime accuracy.

For the assignment, include the real table, three verbatim outputs with annotations, and the statement: **RL did not run; weights were fixed.** The next experiment is to create reviewed training and held-out cases, then compare the frozen Q4 baseline with supervised and RL adapters. These five smoke questions are not an RL training dataset.
