import re
import unittest
from collections import Counter, defaultdict

from lexical_stress_benchmark.benchmark.cross_sentence_evaluator import (
    evaluate_cross_sentence_stressification,
    open_cross_sentence_dataset,
)


class TestCrossSentenceBenchmark(unittest.TestCase):
    def test_dataset_integrity(self):
        df = open_cross_sentence_dataset()
        self.assertEqual(len(df), 160)
        self.assertEqual(df["PairId"].nunique(), 80)
        self.assertEqual(df["Form"].nunique(), 40)

        # Every form must be strictly 1:1 balanced across its two senses
        form_senses = defaultdict(Counter)
        for _, row in df.iterrows():
            form_senses[row["Form"]][row["TargetStressed"]] += 1
        for form, counts in form_senses.items():
            self.assertEqual(len(counts), 2, f"{form} does not have 2 senses: {counts}")
            vals = set(counts.values())
            self.assertEqual(len(vals), 1, f"{form} is not 1:1 balanced: {counts}")

        # Every pair must have 2 passages with distinct senses and matching pattern
        for pair_id, grp in df.groupby("PairId"):
            self.assertEqual(len(grp), 2, f"Pair {pair_id} does not have 2 rows")
            self.assertEqual(grp["Pattern"].nunique(), 1)
            self.assertEqual(grp["Form"].nunique(), 1)
            self.assertEqual(grp["TargetStressed"].nunique(), 2)

    def test_oracle_scores_100_percent(self):
        df = open_cross_sentence_dataset()
        gold_by_plain = {row["StressedText"].replace("+", ""): row["StressedText"] for _, row in df.iterrows()}

        res = evaluate_cross_sentence_stressification(lambda text: gold_by_plain[text], show_progress=False)
        self.assertAlmostEqual(res["strict_pair_accuracy"], 1.0)
        self.assertAlmostEqual(res["target_accuracy"], 1.0)
        self.assertAlmostEqual(res["passage_target_accuracy"], 1.0)
        self.assertAlmostEqual(res["same_answer_pair_rate"], 0.0)
        self.assertAlmostEqual(res["non_target_word_accuracy"], 1.0)
        self.assertEqual(res["total_pairs"], 80)
        self.assertEqual(res["total_passages"], 160)
        self.assertEqual(res["total_targets"], 200)

    def test_context_blind_constant_stress_scores_zero_pairs(self):
        df = open_cross_sentence_dataset()
        # Pick one fixed stress variant per form regardless of context
        fixed_variant = {}
        for _, row in df.iterrows():
            fixed_variant.setdefault(row["Form"].lower(), row["TargetStressed"])

        uk_word_re = re.compile(r"[А-Яа-яІіЇїЄєҐґ]+(?:['’\-][А-Яа-яІіЇїЄєҐґ]+)*")

        def blind_stressify(text: str) -> str:
            def repl(m: re.Match) -> str:
                w = m.group(0)
                if w.lower() in fixed_variant:
                    sv = fixed_variant[w.lower()]
                    return sv[0].upper() + sv[1:] if w[0].isupper() else sv
                return w

            return uk_word_re.sub(repl, text)

        res = evaluate_cross_sentence_stressification(blind_stressify, show_progress=False)
        self.assertAlmostEqual(res["strict_pair_accuracy"], 0.0)
        self.assertAlmostEqual(res["target_accuracy"], 0.5)
        self.assertAlmostEqual(res["same_answer_pair_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
