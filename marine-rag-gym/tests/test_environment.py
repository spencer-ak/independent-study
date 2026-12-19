import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from marine_rag_gym import LocalRetriever, MarineRAGEnv, load_jsonl
from marine_rag_gym.integrations import configure_rag_gym, search_r1_record

ROOT = Path(__file__).resolve().parents[1]


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.passages = load_jsonl(ROOT / "data/corpus.jsonl")
        self.tasks = load_jsonl(ROOT / "data/checked_smoke_tasks.jsonl")
        self.retriever = LocalRetriever(self.passages)
        self.env = MarineRAGEnv(self.retriever, self.tasks)

    def start(self, task="smoke-imperia-channels"):
        return self.env.reset(seed=3, options={"task_id": task})

    def test_private_references_do_not_reach_observation(self):
        obs, info = self.start()
        serialized = json.dumps([obs, info])
        self.assertNotIn("accepted_answers", serialized)
        self.assertNotIn("supporting_passage_ids", serialized)
        self.assertNotIn("12 and 16", serialized)
        obs["history"].append({"injected": "reference"})
        self.assertEqual(self.env._observation()["history"], [])

    def test_correct_answer_requires_retrieved_support(self):
        answer = {"type": "answer", "answer": "12 and 16", "citations": ["passage-b64e84acbd49"]}
        self.start()
        self.assertEqual(self.env.step(answer)[1], 0)
        self.start()
        self.env.step({"type": "search", "query": "Imperia Harbormaster VHF"})
        _, reward, ended, truncated, info = self.env.step(answer)
        self.assertEqual(reward, 1)
        self.assertTrue(ended)
        self.assertFalse(truncated)
        self.assertEqual(info["reason"], "supported_answer")

    def test_wrong_port_and_wrong_citation_cannot_earn_reward(self):
        self.start()
        self.env.step({"type": "search", "query": "Imperia Ischia VHF"})
        result = self.env.step({"type": "answer", "answer": "13 and 16", "citations": ["passage-84101b1ac6da"]})
        self.assertEqual(result[1], 0)
        self.start()
        self.env.step({"type": "search", "query": "Imperia Ischia VHF"})
        result = self.env.step({"type": "answer", "answer": "12 and 16", "citations": ["passage-84101b1ac6da"]})
        self.assertEqual(result[1], 0)

    def test_retrieval_does_not_index_reference_answers(self):
        self.assertEqual(self.retriever.retrieve("xzy_unindexed_secret")[0], [])
        self.assertEqual(len(self.retriever.documents), 10)
        self.assertTrue(all(p["source_kind"] == "published_retrieved_context" for p in self.retriever.documents.values()))

    def test_abstaining_always_does_not_win(self):
        scores = []
        for task in self.tasks:
            self.start(task["id"])
            scores.append(self.env.step({"type": "abstain"})[1])
        self.assertEqual(scores.count(1), 1)
        self.assertEqual(scores.count(0), 4)

    def test_invalid_actions_use_budget_and_truncate(self):
        self.start()
        for step in range(4):
            _, reward, ended, truncated, _ = self.env.step("not JSON")
            self.assertEqual(reward, -0.1)
            self.assertFalse(ended)
            self.assertEqual(truncated, step == 3)
        with self.assertRaises(RuntimeError):
            self.env.step({"type": "abstain"})

    def test_same_seed_selects_same_case(self):
        first = self.env.reset(seed=17)
        second = self.env.reset(seed=17)
        self.assertEqual(first, second)

    def test_unreviewed_data_cannot_be_used_as_rewards(self):
        task = dict(self.tasks[0], review_status="unreviewed")
        with self.assertRaises(ValueError):
            MarineRAGEnv(self.retriever, [task])

    def test_annotations_with_missing_evidence_are_rejected(self):
        task = dict(self.tasks[0], evidence=[{"passage_id": self.tasks[0]["supporting_passage_ids"][0], "quote": "unsupported invented evidence"}])
        with self.assertRaises(ValueError):
            MarineRAGEnv(self.retriever, [task])

    def test_every_checked_answer_can_be_retrieved_and_scored(self):
        for task in self.tasks:
            if not task["answerable"]:
                continue
            self.start(task["id"])
            self.env.step({"type": "search", "query": task["question"]})
            outcome = self.env.step({"type": "answer", "answer": task["accepted_answers"][0], "citations": task["supporting_passage_ids"]})
            self.assertEqual(outcome[1], 1, task["id"])

    def test_search_r1_exports_are_smoke_data_with_custom_reward(self):
        record = search_r1_record(self.tasks[0])
        self.assertEqual(record["extra_info"]["split"], "smoke")
        self.assertFalse(record["extra_info"]["training_eligible"])
        self.assertTrue(record["extra_info"]["requires_custom_reward"])
        self.assertIn("target", record["reward_model"]["ground_truth"])

    def test_rag_gym_adapter_with_actual_upstream_environment_core(self):
        def load(name, file):
            spec = importlib.util.spec_from_file_location(name, ROOT / "tests/upstream_reference" / file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        state = load("reference_state", "state.py").State
        action = load("reference_action", "action.py").Action
        stub = types.ModuleType("rag_gym")
        stub.State, stub.Action = state, action
        stub.RetrievalSystemCached = None
        stub.EMReward = lambda: None
        with patch.dict(sys.modules, {"rag_gym": stub}):
            upstream_env = load("reference_env", "env.py").Env
        env = upstream_env(max_iter=4, k=3)
        observation, _ = configure_rag_gym(env, self.retriever, self.tasks[0])
        self.assertNotIn("12 and 16", json.dumps(observation.return_as_json(return_documents=True)))
        observation, reward, ended, _, _ = env.step(action(query="Imperia Harbormaster VHF"))
        self.assertEqual(reward, -0.01)
        answer = json.dumps({"type": "answer", "answer": "12 and 16", "citations": ["passage-b64e84acbd49"]})
        _, reward, ended, _, _ = env.step(action(answer=answer))
        self.assertTrue(ended)
        self.assertEqual(reward, 1)


if __name__ == "__main__":
    unittest.main()
