"""Adapters for existing frameworks; their GPU training stacks remain optional."""

import json

from .environment import grade_final, parse_action, validate_task


class RAGGymReward:
    """RAG-Gym reward callback for an answer containing our final-action JSON."""

    def __init__(self, task, search_cost=0.01):
        self._task = task
        self.search_cost = search_cost

    def __call__(self, state, action, next_state=None):
        if action.query is not None:
            return -self.search_cost
        try:
            final = parse_action(action.answer)
            if final["type"] == "search":
                return -0.1
        except (ValueError, TypeError):
            return -0.1
        seen = {doc["id"] for item in state.history.return_as_json(return_documents=True) for doc in item["documents"]}
        return grade_final(self._task, final, seen)[0]


def configure_rag_gym(env, retriever, task, search_cost=0.01):
    """Attach to rag_gym.make(retriever_name=None, corpus_name=None, ...).

    Serialize State with return_as_json(return_documents=True) for the model.
    The placeholder truth activates upstream's reward callback without exposing
    the reference answer through the State object.
    """
    validate_task(retriever, task)
    env.retrieval_system = retriever
    env.reward_model = RAGGymReward(task, search_cost)
    env.retriever_name, env.corpus_name = "marine-bm25", "marinechat-snapshot"
    return env.reset(question=task["question"], truth="scored_by_private_callback")


def search_r1_record(task):
    """Dataset-format adapter; a marine citation-aware reward hook is still needed."""
    prompt = (
        "Answer using the local maritime document snapshot. You may search with "
        "<search>query</search>. Finish with <answer> containing a JSON object: "
        '{"type":"answer","answer":"short value","citations":["passage-id"]}. '
        'If the snapshot lacks the answer, use {"type":"abstain"}. '
        "Do not use present-day knowledge to replace the supplied snapshot. "
        f"Question: {task['question']}"
    )
    return {
        "data_source": "marinechat_smoke",
        "prompt": [{"role": "user", "content": prompt}],
        "ability": "evidence-grounded-maritime-qa",
        "reward_model": {
            "style": "rule",
            "ground_truth": {
                "target": task["accepted_answers"],
                "answerable": task["answerable"],
                "supporting_passage_ids": task["supporting_passage_ids"],
            },
        },
        "extra_info": {"index": task["id"], "split": task["split"], "training_eligible": False, "requires_custom_reward": True},
    }


def write_exports(folder, tasks, passages):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "search_r1_smoke.jsonl").open("w") as output:
        for task in tasks:
            output.write(json.dumps(search_r1_record(task), ensure_ascii=False) + "\n")
    with (folder / "search_r1_corpus.jsonl").open("w") as output:
        for passage in passages:
            output.write(json.dumps({"id": passage["id"], "contents": passage["contents"]}, ensure_ascii=False) + "\n")
