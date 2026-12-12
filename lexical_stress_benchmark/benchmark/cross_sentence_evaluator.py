"""Evaluator for the Cross-Sentence Heteronym Stress Benchmark.

Measures whether a lexical stress prediction system disambiguates Ukrainian
heteronyms when the disambiguating context appears in a preceding sentence
rather than inside the target sentence itself.

Each benchmark pair (A, B) shares an identical target sentence (or target
sentence block) containing one or two occurrences of a heteronym, preceded by
two different context sentences that select opposite senses of that heteronym.
A sentence-level model therefore achieves ~50% target accuracy and 0% strict
pair accuracy (chance level).
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from tqdm import tqdm

from lexical_stress_benchmark.benchmark.sentence_stress_evaluator import (
    SentenceMismatchError,
    evaluate_stress_word_level,
)

DEFAULT_CROSS_SENTENCE_DATASET_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "cross_sentence_stress_dataset.csv"
)

_UK_WORD_RE = re.compile(r"[А-Яа-яІіЇїЄєҐґ]+(?:['’\-][А-Яа-яІіЇїЄєҐґ]+)*")
_UK_VOWEL_RE = re.compile(r"[АаЕеЄєИиІіЇїОоУуЮюЯя]")


def open_cross_sentence_dataset(dataset_path: str | Path | None = None) -> pd.DataFrame:
    """Load the cross-sentence heteronym stress benchmark CSV."""
    path = Path(dataset_path) if dataset_path is not None else DEFAULT_CROSS_SENTENCE_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"The file '{path}' does not exist.")
    return pd.read_csv(path, dtype=str)


def _extract_stressed_words(text: str, stress_mark: str = "+") -> tuple[str, list[tuple[str, str]]]:
    """Return plain text and ``(plain_word, stressed_word)`` pairs for Ukrainian words."""
    plain_chars: list[str] = []
    stress_after: set[int] = set()
    for ch in text:
        if ch == stress_mark:
            if plain_chars:
                stress_after.add(len(plain_chars) - 1)
        else:
            plain_chars.append(ch)
    plain = "".join(plain_chars)

    words: list[tuple[str, str]] = []
    for match in _UK_WORD_RE.finditer(plain):
        start, end = match.span()
        surface = match.group(0)
        pieces: list[str] = []
        for idx, ch in enumerate(surface):
            pieces.append(ch)
            if (start + idx) in stress_after:
                pieces.append(stress_mark)
        words.append((surface, "".join(pieces)))
    return plain, words


def _parse_occurrences(raw: str) -> list[int]:
    return [int(part) for part in str(raw).split(";") if part.strip() != ""]


def evaluate_cross_sentence_stressification(
    stressify_text_function: Callable[[str], str],
    dataset_path: str | Path | None = None,
    stress_mark: str = "+",
    show_progress: bool = True,
    raise_on_mismatch: bool = True,
    ignore_mismatch: bool = False,
) -> dict[str, Any]:
    """Evaluate a stressifier on the Cross-Sentence Heteronym Stress Benchmark.

    Args:
        stressify_text_function: Callable taking a multi-sentence Ukrainian
            passage (plain text) and returning the same text with ``stress_mark``
            placed immediately after each stressed vowel.
        dataset_path: Optional override path to the benchmark CSV.
        stress_mark: Stress symbol used by ``stressify_text_function`` (default ``"+"``).
        show_progress: Show a tqdm progress bar (default ``True``).
        raise_on_mismatch: Raise ``SentenceMismatchError`` if the predicted text
            alters the underlying plain text (default ``True``).
        ignore_mismatch: If ``True`` (and ``raise_on_mismatch=False``), skip
            mismatched passages instead of counting them as incorrect.

    Returns:
        Dictionary containing:
          - ``strict_pair_accuracy``: fraction of A/B pairs where EVERY target
            mention in BOTH passages is stressed correctly.
          - ``target_accuracy``: fraction of individual target heteronym
            mentions stressed correctly.
          - ``passage_target_accuracy``: fraction of passages where all target
            mentions are stressed correctly.
          - ``same_answer_pair_rate``: fraction of pairs where the system assigns
            the exact same stress pattern to the target mentions in A and B
            (diagnostic for cross-sentence context blindness).
          - ``non_target_word_accuracy``: word accuracy across all non-target
            multisyllabic words.
          - ``by_pattern``: per-pattern breakdown (``1-sent``, ``multi-mention``,
            ``2-sent-bridge``, ``dialogue``).
    """
    df = open_cross_sentence_dataset(dataset_path)

    total_targets = 0
    correct_targets = 0
    total_passages = 0
    correct_passages = 0
    non_target_total = 0
    non_target_correct = 0

    pair_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pattern_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"targets_ok": 0, "targets_n": 0, "passages_ok": 0, "passages_n": 0, "pairs_ok": 0, "pairs_n": 0}
    )

    iterator = tqdm(df.to_dict("records"), desc="Evaluating cross-sentence", disable=not show_progress)
    for row in iterator:
        ref_text = row["StressedText"]
        plain_ref, ref_words = _extract_stressed_words(ref_text, stress_mark="+")
        pred_text = stressify_text_function(plain_ref)
        plain_pred, pred_words = _extract_stressed_words(pred_text, stress_mark=stress_mark)

        if plain_pred.strip() != plain_ref.strip() or len(pred_words) != len(ref_words):
            if raise_on_mismatch:
                raise SentenceMismatchError(
                    f"Passage '{row['Id']}' plain text mismatch between reference and prediction."
                )
            if ignore_mismatch:
                continue

        # Normalize prediction stress mark to '+' for comparison with reference
        if stress_mark != "+":
            pred_words = [(pw, sw.replace(stress_mark, "+")) for pw, sw in pred_words]

        form_lower = row["Form"].lower()
        target_occs = set(_parse_occurrences(row["TargetOccurrences"]))

        target_word_indices: list[int] = []
        form_occ_counter = 0
        for idx, (pw, _) in enumerate(ref_words):
            if pw.lower() == form_lower:
                if form_occ_counter in target_occs:
                    target_word_indices.append(idx)
                form_occ_counter += 1

        target_idx_set = set(target_word_indices)
        passage_all_targets_ok = True
        pred_target_signatures: list[str] = []

        for idx in target_word_indices:
            ref_sw = ref_words[idx][1].lower()
            pred_sw = pred_words[idx][1].lower() if idx < len(pred_words) else ""
            ok = evaluate_stress_word_level(ref_sw, pred_sw, stress_symbol="+")
            total_targets += 1
            pattern_stats[row["Pattern"]]["targets_n"] += 1
            if ok:
                correct_targets += 1
                pattern_stats[row["Pattern"]]["targets_ok"] += 1
            else:
                passage_all_targets_ok = False
            pred_target_signatures.append(pred_sw)

        for idx, (pw, ref_sw) in enumerate(ref_words):
            if idx in target_idx_set:
                continue
            if len(_UK_VOWEL_RE.findall(pw)) <= 1 or "+" not in ref_sw:
                continue
            pred_sw = pred_words[idx][1].lower() if idx < len(pred_words) else ""
            non_target_total += 1
            if evaluate_stress_word_level(ref_sw.lower(), pred_sw, stress_symbol="+"):
                non_target_correct += 1

        total_passages += 1
        pattern_stats[row["Pattern"]]["passages_n"] += 1
        if passage_all_targets_ok:
            correct_passages += 1
            pattern_stats[row["Pattern"]]["passages_ok"] += 1

        pair_records[row["PairId"]].append(
            {
                "pattern": row["Pattern"],
                "ok": passage_all_targets_ok,
                "pred_sig": tuple(pred_target_signatures),
            }
        )

    total_pairs = 0
    strict_pairs_ok = 0
    same_answer_pairs = 0
    for entries in pair_records.values():
        if len(entries) != 2:
            continue
        pat = entries[0]["pattern"]
        total_pairs += 1
        pattern_stats[pat]["pairs_n"] += 1
        if entries[0]["ok"] and entries[1]["ok"]:
            strict_pairs_ok += 1
            pattern_stats[pat]["pairs_ok"] += 1
        if entries[0]["pred_sig"] == entries[1]["pred_sig"]:
            same_answer_pairs += 1

    by_pattern = {
        pat: {
            "strict_pair_accuracy": st["pairs_ok"] / st["pairs_n"] if st["pairs_n"] else 0.0,
            "target_accuracy": st["targets_ok"] / st["targets_n"] if st["targets_n"] else 0.0,
            "passage_target_accuracy": st["passages_ok"] / st["passages_n"] if st["passages_n"] else 0.0,
            "pairs": st["pairs_n"],
            "targets": st["targets_n"],
        }
        for pat, st in sorted(pattern_stats.items())
    }

    return {
        "strict_pair_accuracy": strict_pairs_ok / total_pairs if total_pairs else 0.0,
        "target_accuracy": correct_targets / total_targets if total_targets else 0.0,
        "passage_target_accuracy": correct_passages / total_passages if total_passages else 0.0,
        "same_answer_pair_rate": same_answer_pairs / total_pairs if total_pairs else 0.0,
        "non_target_word_accuracy": non_target_correct / non_target_total if non_target_total else 0.0,
        "total_pairs": total_pairs,
        "total_passages": total_passages,
        "total_targets": total_targets,
        "by_pattern": by_pattern,
    }
