"""RAG-Gym-style search episodes with private reference answers.

Rewards validate a narrow answer and its annotated citation against a frozen
passage snapshot. They do not judge arbitrary explanations or current seamanship.
"""

from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from collections import Counter
from copy import deepcopy
from pathlib import Path


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def normalized_answer(text: str) -> str:
    return " ".join(tokens(text))


class LocalRetriever:
    """Small BM25 index with RAG-Gym's retrieve(query, k, rrf_k) interface."""

    def __init__(self, passages: list[dict]):
        self.documents = {p["id"]: deepcopy(p) for p in passages}
        if len(self.documents) != len(passages):
            raise ValueError("Duplicate passage IDs")
        self._terms = {key: Counter(tokens(p["contents"])) for key, p in self.documents.items()}
        self._df = Counter(term for terms in self._terms.values() for term in terms)
        self._average_length = sum(sum(t.values()) for t in self._terms.values()) / max(1, len(passages))

    def retrieve(self, query: str, k: int = 3, rrf_k: int | None = None):
        del rrf_k  # One retrieval method; reciprocal-rank fusion is unnecessary.
        if not isinstance(query, str) or not 1 <= k <= 20:
            raise ValueError("Expected a string query and 1 <= k <= 20")
        scored = []
        for doc_id, terms in self._terms.items():
            score = 0.0
            length = sum(terms.values())
            for term in set(tokens(query)):
                frequency = terms[term]
                if not frequency:
                    continue
                inverse_frequency = math.log(1 + (len(self.documents) - self._df[term] + 0.5) / (self._df[term] + 0.5))
                denominator = frequency + 1.2 * (0.25 + 0.75 * length / max(1, self._average_length))
                score += inverse_frequency * frequency * 2.2 / denominator
            if score > 0:
                scored.append((score, doc_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        documents, scores = [], []
        for score, doc_id in scored[:k]:
            passage = self.documents[doc_id]
            documents.append({"id": doc_id, "title": passage["title"], "content": passage["contents"]})
            scores.append(score)
        return documents, scores


def parse_action(value: dict | str) -> dict:
    if isinstance(value, str):
        if len(value) > 16000:
            raise ValueError("Action is too long")
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("An action must be a JSON object")
    kind = value.get("type")
    if kind == "search":
        if set(value) != {"type", "query"} or not isinstance(value["query"], str) or not value["query"].strip() or len(value["query"]) > 500:
            raise ValueError("Search requires one nonempty query of at most 500 characters")
    elif kind == "answer":
        if set(value) != {"type", "answer", "citations"} or not isinstance(value["answer"], str):
            raise ValueError("Answer requires an answer string and citation list")
        citations = value["citations"]
        if not isinstance(citations, list) or not all(isinstance(p, str) for p in citations) or len(set(citations)) != len(citations):
            raise ValueError("Citations must be distinct passage IDs")
    elif kind == "abstain":
        if set(value) != {"type"}:
            raise ValueError("Abstain has no additional fields")
    else:
        raise ValueError("Unknown action type")
    return deepcopy(value)


def grade_final(task: dict, action: dict, seen: set[str]) -> tuple[float, str]:
    """Only accept a checked alias with a seen, annotated supporting passage."""
    if action["type"] == "abstain":
        return (1.0, "correct_abstention") if not task["answerable"] else (0.0, "missed_answer")
    if not task["answerable"]:
        return 0.0, "unsupported_answer"
    accepted = {normalized_answer(a) for a in task["accepted_answers"]}
    if normalized_answer(action["answer"]) not in accepted:
        return 0.0, "incorrect_answer"
    cited = set(action["citations"])
    support = set(task["supporting_passage_ids"])
    if not cited or not cited <= seen or not cited <= support:
        return 0.0, "unsupported_citation"
    return 1.0, "supported_answer"


def validate_task(retriever: LocalRetriever, task: dict):
    if task.get("review_status") != "checked_against_released_snapshot":
        raise ValueError("Unreviewed reference answers cannot supply training rewards")
    if not isinstance(task.get("answerable"), bool):
        raise ValueError("Answerability must be explicitly true or false")
    if not task["answerable"]:
        if task["accepted_answers"] or task["supporting_passage_ids"]:
            raise ValueError("Missing-information cases cannot also contain accepted answers")
        return
    if not task["accepted_answers"] or not all(isinstance(a, str) and normalized_answer(a) for a in task["accepted_answers"]) or not task["supporting_passage_ids"]:
        raise ValueError("Answerable tasks need checked answers and evidence")
    evidence = {item["passage_id"]: item["quote"] for item in task["evidence"]}
    for doc_id in task["supporting_passage_ids"]:
        passage = retriever.documents.get(doc_id)
        if not passage or not evidence.get(doc_id) or evidence[doc_id] not in passage["contents"]:
            raise ValueError("Evidence quote is missing from its passage")


class MarineRAGEnv:
    """Structured-observation reset/step API, following the RAG-Gym pattern.

    This is an LLM environment, not a Gymnasium numeric-space subclass.
    """

    def __init__(self, retriever: LocalRetriever, tasks: list[dict], max_steps: int = 4, k: int = 3, search_cost: float = 0.01):
        if max_steps < 2 or not 1 <= k <= 20 or not 0 <= search_cost < 1:
            raise ValueError("Invalid episode limits or search cost")
        self.retriever = retriever
        self._tasks = {task["id"]: deepcopy(task) for task in tasks}
        if not self._tasks or len(self._tasks) != len(tasks):
            raise ValueError("Supply checked tasks with unique IDs")
        for task in self._tasks.values():
            validate_task(retriever, task)
        self.max_steps, self.k, self.search_cost = max_steps, k, search_cost
        self._rng = random.Random()
        self._task = None
        self._done = True

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng.seed(seed)
        task_id = (options or {}).get("task_id")
        self._task = self._tasks[task_id] if task_id is not None else self._rng.choice(list(self._tasks.values()))
        self._steps, self._seen, self._history = 0, set(), []
        self._done = False
        return self._observation(), self._info()

    def _observation(self):
        return {"question": self._task["question"], "history": deepcopy(self._history), "steps_remaining": self.max_steps - self._steps}

    def _info(self, reason: str | None = None):
        info = {"steps": self._steps, "max_steps": self.max_steps, "split": self._task["split"]}
        if reason:
            info["reason"] = reason
        return info

    def step(self, action: dict | str):
        if self._done:
            raise RuntimeError("Call reset before stepping a new or finished episode")
        self._steps += 1
        terminated, reason = False, None
        try:
            action = parse_action(action)
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            reward, reason = -0.1, "invalid_action"
            self._history.append({"error": str(error)})
        else:
            if action["type"] == "search":
                documents, _ = self.retriever.retrieve(action["query"], k=self.k)
                self._seen.update(doc["id"] for doc in documents)
                self._history.append({"query": action["query"], "documents": documents})
                reward = -self.search_cost
            else:
                reward, reason = grade_final(self._task, action, self._seen)
                self._history.append({"final_action": action})
                terminated = True
        truncated = self._steps >= self.max_steps and not terminated
        self._done = terminated or truncated
        return self._observation(), reward, terminated, truncated, self._info(reason)

    def close(self):
        self._done = True
