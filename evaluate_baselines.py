"""Evaluate simple, reproducible non-model baselines on the held-out set."""

import json
import re
import sys
from pathlib import Path

from validate_dataset import cross_split_issues, normalize, read_jsonl, validate_example


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "static_dataset" / "data"
WORD = re.compile(r"\w+(?:['’\-]\w+)*", re.UNICODE)


def truncate_words(text, limit=120):
    words = text.split()
    return " ".join(words[:limit])


def rouge_l_f1(reference, prediction):
    reference_words = WORD.findall(reference.casefold())
    prediction_words = WORD.findall(prediction.casefold())
    if not reference_words or not prediction_words:
        return 0.0

    previous = [0] * (len(prediction_words) + 1)
    for reference_word in reference_words:
        current = [0]
        for index, prediction_word in enumerate(prediction_words, 1):
            if reference_word == prediction_word:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current

    common = previous[-1]
    precision = common / len(prediction_words)
    recall = common / len(reference_words)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def validate_rows(train, test):
    for split_name, rows in (("train", train), ("test", test)):
        if not rows:
            raise ValueError(f"{split_name} data is empty")
        for row in rows:
            problems = validate_example(row)
            if problems:
                raise ValueError(f"{split_name} {row.get('id', '<unknown>')}: {'; '.join(problems)}")
    overlaps = cross_split_issues(train, test)
    if overlaps:
        raise ValueError(overlaps[0])


def evaluate_records(train, test):
    validate_rows(train, test)
    labels = {}
    for row in train:
        if row["task"] != "acronym":
            continue
        key = row["canonical_acronym"]
        candidate = row["expected_expansion"]
        if key in labels and normalize(labels[key]) != normalize(candidate):
            raise ValueError(f"Conflicting training expansions for {key}")
        labels[key] = candidate

    acronym_rows = [row for row in test if row["task"] == "acronym"]
    summary_rows = [row for row in test if row["task"] == "summarization"]
    if not acronym_rows or not summary_rows:
        raise ValueError("Held-out data must include both task types")

    def matches(row):
        prediction = labels.get(row["canonical_acronym"])
        accepted = row.get("accepted_expansions", [])
        return prediction is not None and normalize(prediction) in {
            normalize(value) for value in accepted
        }

    acronym_correct = sum(matches(row) for row in acronym_rows)
    flagged = [row for row in acronym_rows if row.get("ambiguous") is True]
    summary_scores = [
        rouge_l_f1(row["reference_summary"], truncate_words(row["input"]))
        for row in summary_rows
    ]
    return {
        "acronym_total": len(acronym_rows),
        "acronym_correct": acronym_correct,
        "acronym_unseen": sum(row["canonical_acronym"] not in labels for row in acronym_rows),
        "flagged_total": len(flagged),
        "flagged_correct": sum(matches(row) for row in flagged),
        "summary_total": len(summary_rows),
        "summary_rouge_l_f1_mean": sum(summary_scores) / len(summary_scores),
    }


def main():
    try:
        train = read_jsonl(DATA / "train.jsonl")
        test = read_jsonl(DATA / "test.jsonl")
        result = evaluate_records(train, test)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"ERROR: baseline evaluation could not run: {exc}", file=sys.stderr)
        return 1

    total = result["acronym_total"]
    flagged_total = result["flagged_total"]
    print("Baseline: training-label lookup for acronyms; first-120-word extract for summaries.")
    print(
        f"ACRONYM_EXACT_MATCH: {result['acronym_correct']}/{total} "
        f"({100 * result['acronym_correct'] / total:.2f}%)"
    )
    print(
        f"ACRONYM_UNSEEN_LABELS: {result['acronym_unseen']}/{total}"
    )
    if flagged_total:
        print(
            f"FLAGGED_SUBSET_EXACT_MATCH: {result['flagged_correct']}/{flagged_total} "
            f"({100 * result['flagged_correct'] / flagged_total:.2f}%)"
        )
    else:
        print("FLAGGED_SUBSET_EXACT_MATCH: no flagged cases")
    print(
        f"SUMMARY_ROUGE_L_F1_MEAN: {100 * result['summary_rouge_l_f1_mean']:.2f}% "
        f"over {result['summary_total']} examples"
    )
    print("SUMMARY_HALLUCINATION_RATE: not measured; no manual claim audit was run")
    print("BASELINE_EVALUATION_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
