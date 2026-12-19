"""Scripted environment demonstration. This does not run or train a model."""

import json
from pathlib import Path

from .environment import LocalRetriever, MarineRAGEnv, load_jsonl


def main():
    root = Path(__file__).resolve().parents[1]
    tasks = load_jsonl(root / "data/checked_smoke_tasks.jsonl")
    retriever = LocalRetriever(load_jsonl(root / "data/corpus.jsonl"))
    env = MarineRAGEnv(retriever, tasks)
    observation, info = env.reset(seed=1, options={"task_id": "smoke-imperia-channels"})
    trace = {"agent": "scripted_oracle_demonstration", "model_inference": False, "initial_observation": observation, "steps": []}
    actions = [
        {"type": "search", "query": "Imperia Harbormaster VHF"},
        {"type": "answer", "answer": "12 and 16", "citations": ["passage-b64e84acbd49"]},
    ]
    total = 0.0
    for action in actions:
        observation, reward, terminated, truncated, info = env.step(action)
        total += reward
        trace["steps"].append({"action": action, "observation": observation, "reward": reward, "terminated": terminated, "truncated": truncated, "info": info})
    trace["episode_return"] = total
    folder = root / "examples"
    folder.mkdir(exist_ok=True)
    (folder / "scripted-demo.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"agent": trace["agent"], "steps": len(actions), "episode_return": total, "result": info["reason"], "transcript": "examples/scripted-demo.json"}, indent=2))


if __name__ == "__main__":
    main()
