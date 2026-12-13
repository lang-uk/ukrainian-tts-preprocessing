import sys
from pathlib import Path

from ukrainian_word_stress import OnAmbiguity, Stressifier

REPO_ROOT = str(Path(__file__).resolve().parents[2])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from lexical_stress_benchmark import evaluate_cross_sentence_stressification

stressify = Stressifier(stress_symbol="+", on_ambiguity=OnAmbiguity.First)


def custom_stressify(text: str) -> str:
    return stressify(text)


if __name__ == "__main__":
    results = evaluate_cross_sentence_stressification(custom_stressify)

    print("Ukrainian Word Stress — Cross-Sentence Benchmark results:")
    print(f"{'Strict Pair Accuracy:':35} {results['strict_pair_accuracy'] * 100:.2f}%")
    print(f"{'Target Heteronym Accuracy:':35} {results['target_accuracy'] * 100:.2f}%")
    print(f"{'Passage Target Accuracy:':35} {results['passage_target_accuracy'] * 100:.2f}%")
    print(f"{'Same-Answer Pair Rate:':35} {results['same_answer_pair_rate'] * 100:.2f}%")
    print(f"{'Non-Target Word Accuracy:':35} {results['non_target_word_accuracy'] * 100:.2f}%")
    print("\nBy pattern:")
    for pattern, metrics in results["by_pattern"].items():
        print(
            f"  {pattern:15} pair={metrics['strict_pair_accuracy'] * 100:5.2f}%  "
            f"target={metrics['target_accuracy'] * 100:5.2f}%  (n_pairs={metrics['pairs']})"
        )
