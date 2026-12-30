import json
import statistics
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation import score


class ItemScoringTests(unittest.TestCase):
    def test_partial_credit_only_on_three_locomo_categories(self):
        votes = {"scores": [[0.5, 0.5]] * 5}
        for category in ("single-hop", "multi-hop", "commonsense"):
            with self.subTest(category=category):
                self.assertEqual(
                    score.score_item("locomo_plus_act", category, None, votes), (0.5, [0.5] * 5)
                )
        for name, category in [
            ("locomo_plus_act", "temporal"),
            ("locomo_plus_act", "adversarial"),
            ("locomo_plus_act", "cognitive"),
            ("evermembench_act", "open-ended"),
            ("longmemeval_act", "single-hop"),
        ]:
            with self.subTest(name=name, category=category), self.assertRaises(ValueError):
                score.score_item(name, category, None, votes)

    def test_plurality_across_ten_votes(self):
        votes = {"scores": [[0.5, 0.5], [1, 1], [1, 0], [0, 0.5], [0.5, 0]]}
        final, runs = score.score_item("locomo_plus_act", "multi-hop", None, votes)
        self.assertEqual(final, 0.5)
        self.assertEqual(runs, [0.5, 1, 0.5, 0.25, 0.25])

    def test_ties_require_a_tied_grade(self):
        for pairs in ([[0, 1]] * 5, [[0, 1]] * 4 + [[0.5, 0.5]]):
            with self.subTest(pairs=pairs):
                args = "locomo_plus_act", "commonsense", None
                with self.assertRaisesRegex(ValueError, "Tied modes"):
                    score.score_item(*args, {"scores": pairs})
                for invalid in (0.5, True, "1"):
                    with self.assertRaises(ValueError):
                        score.score_item(*args, {"scores": pairs, "tie_break": invalid})
                final, runs = score.score_item(*args, {"scores": pairs, "tie_break": 0})
                self.assertEqual(final, 0)
                self.assertEqual(runs, [0.5] * 5)

    def test_bad_judge_votes(self):
        votes = [[0, 1]] * 4
        for row in [
            {"scores": votes},
            {"scores": votes + [[1]]},
            {"scores": votes + [[True, 0]]},
            {"scores": votes + [["0", 1]]},
            {"scores": votes + [[0.25, 1]]},
            {"scores": votes + [[0, 0]], "tie_break": 0},
            {"scores": votes + [[0, 0]], "predictions": ["A"] * 5},
        ]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                score.score_item("locomo_plus_act", "single-hop", None, row)

    def test_multiple_choice_requires_three_correct_predictions(self):
        args = "evermembench_act", "multiple-choice", "B"
        self.assertEqual(score.score_item(*args, {"predictions": list("BbBAC")}), (1, [1, 1, 1, 0, 0]))
        self.assertEqual(score.score_item(*args, {"predictions": list("BBACD")}), (0, [1, 1, 0, 0, 0]))
        for row in (
            {"predictions": ["B"] * 4},
            {"predictions": ["B"] * 4 + ["B or C"]},
            {"predictions": ["B"] * 5, "tie_break": 1},
            {"scores": [[0, 1]] * 5},
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                score.score_item(*args, row)


class BenchmarkScoringTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.votes = self.root / "votes.jsonl"

    def write_fixture(self, sizes):
        categories = {
            "locomo_plus_act": "single-hop",
            "evermembench_act": "multiple-choice",
            "longmemeval_act": "temporal",
        }
        responses = {
            "locomo_plus_act": {"scores": [[0.5, 0.5], [0, 1], [0.5, 1], [1, 0.5], [1, 0.5]]},
            "evermembench_act": {"predictions": list("AAABC")},
            "longmemeval_act": {"scores": [[0, 0]] * 3 + [[1, 1], [1, 0]]},
        }
        with self.votes.open("w", encoding="utf-8") as judgments:
            for name, size in sizes.items():
                with (self.root / f"{name}.jsonl").open("w", encoding="utf-8") as questions:
                    for i in range(size):
                        row = {"qid": str(i), "category": categories[name], "answer": "A"}
                        vote = {"qid": str(i), "dataset": name, **responses[name]}
                        print(json.dumps(row), file=questions)
                        print(json.dumps(vote), file=judgments)

    def test_all_5287_items_and_equal_dataset_weights(self):
        self.write_fixture({"locomo_plus_act": 2387, "evermembench_act": 2400, "longmemeval_act": 500})
        result = score.evaluate(self.root, self.votes)
        first = result["datasets"]["locomo_plus_act"]
        self.assertEqual(first["score"], 50)
        self.assertEqual(first["runs"], [50, 50, 75, 75, 75])
        self.assertAlmostEqual(first["std"], statistics.stdev(first["runs"]))
        self.assertEqual(result["datasets"]["evermembench_act"]["score"], 100)
        self.assertEqual(result["datasets"]["longmemeval_act"]["score"], 0)
        macro = result["average"]
        self.assertEqual(macro["score"], 50)
        self.assertEqual(macro["runs"], [50, 50, 175 / 3, 175 / 3, 125 / 3])
        self.assertAlmostEqual(macro["std"], statistics.stdev(macro["runs"]))

    def test_missing_or_duplicate_rows(self):
        sizes = dict.fromkeys(score.SIZES, 1)
        self.write_fixture(sizes)
        with self.assertRaisesRegex(ValueError, "expected 2387"):
            score.load_questions(self.root)
        with patch.object(score, "SIZES", sizes):
            lines = self.votes.read_text(encoding="utf-8").splitlines(keepends=True)
            for example, message in [
                (lines[1:], "Missing judgments"),
                (lines + lines[:1], "duplicate judgment"),
                ([lines[0].replace('"0"', '"bad"')], "unknown question"),
                (['{"qid":"1","qid":"2"}'], "Duplicate JSON key"),
            ]:
                self.votes.write_text("".join(example), encoding="utf-8")
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    score.evaluate(self.root, self.votes)
            path = self.root / "locomo_plus_act.jsonl"
            path.write_text(path.read_text(encoding="utf-8") * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate qid"):
                score.load_questions(self.root)
