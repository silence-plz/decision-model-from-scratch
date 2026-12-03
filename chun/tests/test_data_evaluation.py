import math
import unittest

from chun.data import DecisionExample, encode_example
from chun.evaluation import (choose_action, diagnostics, fit_temperature,
                             ranked_probability_score, softmax)
from chun.training.synthetic import make_splits


class TinyTokenizer:
    mask_token_id = 1
    cls_token_id = 2
    sep_token_id = 3
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [4 + ord(character) for character in text]


class DataAndEvaluationTests(unittest.TestCase):
    def test_state_only_truncation_preserves_markers_and_labels(self):
        example = DecisionExample("long context " * 20, "Brand?", ["Nike", "Other"], "choice", 1)
        tokenizer = TinyTokenizer()
        full = encode_example(example, tokenizer, 1000)
        short = encode_example(example, tokenizer, len(full["input_ids"]) - 50)
        self.assertEqual(len(short["option_positions"]), 2)
        self.assertTrue(all(short["input_ids"][i] == tokenizer.mask_token_id
                            for i in short["option_positions"]))
        self.assertEqual(short["label"], 1)
        self.assertEqual(short["input_ids"][-1], tokenizer.sep_token_id)
        with self.assertRaises(ValueError):
            encode_example(example, tokenizer, 5)

    def test_schema_rejects_invalid_decisions(self):
        with self.assertRaises(ValueError):
            DecisionExample("x", "q", ["Yes", "No", "Other"], "noul")
        with self.assertRaises(ValueError):
            DecisionExample("x", "q", ["A", "A"], "choice")

    def test_calibration_and_policy(self):
        rows = [[4.0, 0.0], [0.0, 4.0], [3.0, 0.0], [0.0, 3.0]]
        labels = [0, 1, 1, 0]
        temperature = fit_temperature(rows, labels)
        self.assertGreater(temperature, 1.0)
        report = diagnostics([softmax(row, temperature) for row in rows], labels)
        self.assertAlmostEqual(report["accuracy"], 0.5)
        self.assertTrue(math.isfinite(report["nll"]))
        self.assertEqual(choose_action([0.8, 0.2], ["A", "Other"],
                                       error_cost=1, review_cost=0.1)["action"], "review")
        self.assertEqual(choose_action([0.05, 0.95], ["A", "Other"],
                                       error_cost=1, review_cost=0.1)["action"], "review")

    def test_ordinal_metric_and_split_isolation(self):
        self.assertAlmostEqual(ranked_probability_score([0.5, 0.5, 0.0], 1), 0.125)
        splits = make_splits()
        self.assertEqual([len(split) for split in splits], [320, 80, 80, 80])
        states = [set(example.state for example in split) for split in splits]
        for left in range(len(states)):
            for right in range(left + 1, len(states)):
                self.assertFalse(states[left] & states[right])


if __name__ == "__main__":
    unittest.main()
