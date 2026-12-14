import unittest

from lexical_stress_benchmark.benchmark.accuracy import DatasetAccuracy, SentenceAccuracy


class TestHeteronymMacroF1DoubleStress(unittest.TestCase):
    @staticmethod
    def _dataset_from_pairs(plain_word: str, variant_to_preds: dict[str, list[str]]) -> DatasetAccuracy:
        da = DatasetAccuracy()
        sa = SentenceAccuracy()
        for gold_variant, preds in variant_to_preds.items():
            sa.heteronyms_dictionary[plain_word][gold_variant].extend(preds)
        da.update_with_sentence(sa)
        return da

    def test_single_stress_heteronyms_unchanged(self):
        # Perfect separation -> 1.0
        da = self._dataset_from_pairs("замок", {"за+мок": ["за+мок", "за+мок"], "замо+к": ["замо+к", "замо+к"]})
        self.assertAlmostEqual(da.compute_averages(1)["macro_average_f1_across_heteronyms"], 1.0)

        # Constant collapse to one variant: F1("за+мок") = 2/3, F1("замо+к") = 0 -> macro = 1/3
        da_collapse = self._dataset_from_pairs("замок", {"за+мок": ["за+мок"], "замо+к": ["за+мок"]})
        self.assertAlmostEqual(da_collapse.compute_averages(1)["macro_average_f1_across_heteronyms"], 1.0 / 3.0)

    def test_double_stress_gold_accepts_valid_single_stress_prediction(self):
        # Mirrors evaluate_stress_word_level("за+вжди+", "завжди+") == True and ("за+вжди+", "за+вжди") == True
        da = self._dataset_from_pairs(
            "завжди",
            {
                "за+вжди+": ["за+вжди", "завжди+"],
                "завжди+": ["завжди+", "завжди+"],
            },
        )
        # Previously: F1("за+вжди+") was 0.0 because neither single-stress prediction equalled "за+вжди+" literally,
        # capping this 100%-correct single-stress model at macro-F1 = 0.40.
        self.assertAlmostEqual(da.compute_averages(1)["macro_average_f1_across_heteronyms"], 1.0)

    def test_double_stress_gold_still_penalizes_wrong_or_unstressed_prediction(self):
        # Wrong vowel ("одно+го" not in {"о+дного", "одного+"}) -> TP=0, FN=1 for "о+дного+"
        da_wrong = self._dataset_from_pairs(
            "одного",
            {
                "о+дного+": ["одно+го"],
                "одного+": ["одного+"],
            },
        )
        # F1("о+дного+") = 0.0, F1("одного+") = 1.0 -> macro = 0.5
        self.assertAlmostEqual(da_wrong.compute_averages(1)["macro_average_f1_across_heteronyms"], 0.5)

        # Missing stress mark -> TP=0, FN=1
        da_unstressed = self._dataset_from_pairs(
            "одного",
            {
                "о+дного+": ["одного"],
                "одного+": ["одного+"],
            },
        )
        self.assertAlmostEqual(da_unstressed.compute_averages(1)["macro_average_f1_across_heteronyms"], 0.5)

    def test_double_stress_prediction_on_single_stress_gold_is_penalized(self):
        # Predicting both stresses ("за+мо+к") when only "за+мок" is valid must NOT count as TP
        da = self._dataset_from_pairs(
            "замок",
            {
                "за+мок": ["за+мо+к"],
                "замо+к": ["замо+к"],
            },
        )
        # F1("за+мок") = 0.0, F1("замо+к") = 1.0 -> macro = 0.5
        self.assertAlmostEqual(da.compute_averages(1)["macro_average_f1_across_heteronyms"], 0.5)

    def test_wrong_prediction_counts_as_fp_for_matching_other_variant(self):
        # Gold is "одного+" (single stress), model wrongly predicts "о+дного" (which satisfies "о+дного+" but NOT "одного+")
        da = self._dataset_from_pairs(
            "одного",
            {
                "о+дного+": ["о+дного"],
                "одного+": ["о+дного"],
            },
        )
        # For "о+дного+": TP=1, FN=0, FP=1 -> F1 = 2/3; for "одного+": TP=0, FN=1, FP=0 -> F1 = 0 -> macro = 1/3
        self.assertAlmostEqual(da.compute_averages(1)["macro_average_f1_across_heteronyms"], 1.0 / 3.0)


if __name__ == "__main__":
    unittest.main()
