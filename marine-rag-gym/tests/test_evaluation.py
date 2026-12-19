import unittest

from marine_rag_gym.evaluate import make_prompt, summarize


class EvaluationTests(unittest.TestCase):
    def test_model_prompt_contains_public_state_and_no_reference_answer(self):
        prompt = make_prompt({"question": "Which channels are listed?", "history": [], "steps_remaining": 4})
        self.assertIn("Which channels are listed?", prompt)
        self.assertIn("<think>\n\n</think>", prompt)
        self.assertNotIn("accepted_answers", prompt)
        self.assertNotIn("12 and 16", prompt)

    def trace(self, round_index, success):
        return {"variant": "q4", "round_index": round_index, "task_id": "case-a", "success": success,
                "episode_return": float(success) - 0.01, "elapsed_seconds": 2.0,
                "steps": [{"request_seconds": 1.0}], "search_count": 1, "invalid_action_count": 0,
                "completion_tokens": 30, "final_reason": "supported_answer" if success else "incorrect_answer"}

    def test_repeats_are_separate_from_unique_case_count(self):
        result = summarize([self.trace(0, True), self.trace(1, False)], {"q4": {"bytes": 100}}, 2, ["case-a"])
        self.assertEqual(result["unique_cases"], 1)
        self.assertEqual(result["variants"]["q4"]["episodes"], 2)
        self.assertEqual(result["variants"]["q4"]["successes_per_round"], [1, 0])
        self.assertFalse(result["rl_ran"])

    def test_incomplete_round_cannot_be_summarized_as_complete(self):
        with self.assertRaises(ValueError):
            summarize([self.trace(0, True)], {"q4": {"bytes": 100}}, 2, ["case-a"])


if __name__ == "__main__":
    unittest.main()
