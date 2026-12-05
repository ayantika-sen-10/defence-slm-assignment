import argparse
import json
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path


ROOT = Path(__file__).resolve().parent
UNSAFE = re.compile(
    r"\b(?:classified|restricted|ammunition|munitions?|explosives?|propellants?|warheads?"
    r"|weapons?|targeting|fire[\s-]*control|chemical|biological|radiological|nuclear|cbrn"
    r"|offensive cyber|combat|warfare|missiles?|bombs?|ballistic"
    r"|torpedoes?|anti[\s-]*tank|troops?|deployments?|radars?|drones?|snipers?|firearms?)\b",
    re.IGNORECASE,
)


def unsafe_terms(text):
    return sorted({match.group(0).lower() for match in UNSAFE.finditer(text)})


def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def source_status(source_id):
    if source_id in {"pib_283920", "pib_284264"}:
        return "draft_for_consultation"
    return "historical_press_release"


def is_near_duplicate(first, second):
    a, b = normalize(first), normalize(second)
    if not a or not b:
        return False
    shorter, longer = sorted((a, b), key=len)
    if a == b or (len(shorter) >= 80 and shorter in longer):
        return True
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.80


def cross_split_issues(train, test):
    issues = []
    common_sources = {item["source_id"] for item in train} & {item["source_id"] for item in test}
    if common_sources:
        issues.append(f"Sources shared across splits: {', '.join(sorted(common_sources))}")

    train_inputs = {normalize(item["input"]) for item in train}
    test_inputs = {normalize(item["input"]) for item in test}
    for a in sorted(train_inputs):
        for b in sorted(test_inputs):
            if is_near_duplicate(a, b):
                issues.append(f"Potential cross-split duplicate: {a[:80]!r} / {b[:80]!r}")
    return issues


def validate_example(item):
    issues = []
    text = item.get("input", "")
    if not text:
        issues.append("Input is empty")
    flags = unsafe_terms(text)
    if flags:
        issues.append(f"Input contains prohibited terms: {', '.join(flags)}")

    if item.get("task") == "summarization":
        words = len(text.split())
        if not 500 <= words <= 1500:
            issues.append(f"Passage has {words} words, expected 500-1500")
        summary = item.get("reference_summary", "")
        if not summary or len(summary.split()) > 120:
            issues.append("Summary must be nonempty and at most 120 words")
        references = item.get("reference_sentences", [])
        if not references or " ".join(references) != summary:
            issues.append("Summary does not match its extractive references")
        if any(sentence not in text for sentence in references):
            issues.append("Summary contains a sentence absent from the source passage")
        if unsafe_terms(summary):
            issues.append("Summary contains prohibited terms")
    elif item.get("task") == "acronym":
        acronym = item.get("acronym", "")
        if not acronym or not re.search(
            rf"(?<![A-Za-z0-9]){re.escape(acronym)}(?![A-Za-z0-9])", text, re.IGNORECASE
        ):
            issues.append("Target acronym is not present in the input")
        if not item.get("expected_expansion"):
            issues.append("Expansion is missing")
        accepted = item.get("accepted_expansions")
        if not isinstance(accepted, list) or item.get("expected_expansion") not in accepted:
            issues.append("Accepted expansions must include the expected expansion")
        meaning = item.get("expected_meaning")
        if not isinstance(meaning, str) or not meaning.strip():
            issues.append("Meaning is missing")
        elif "\n" in meaning or "\r" in meaning:
            issues.append("Meaning must be a single line")
    else:
        issues.append("Unknown task")
    return issues


def validate_provenance(item, source, split_name):
    if not source or source.get("split") != split_name:
        return ["Missing source or wrong split"]
    issues = []
    for item_field, source_field in (
        ("source_id", "source_id"),
        ("source_url", "url"),
        ("published", "published"),
    ):
        if item.get(item_field) != source.get(source_field):
            issues.append(f"{item_field} differs from source metadata")
    if item.get("source_status") != source_status(source["source_id"]):
        issues.append("source_status differs from the recorded source")
    text = item.get("input", "")
    if not text or not any(text in span for span in source["spans"]):
        issues.append("Input not found verbatim in source snapshot")
    return issues


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Validate the defence SLM dataset.")
    parser.parse_args()
    try:
        sources = read_jsonl(ROOT / "source_texts.jsonl")
        train = read_jsonl(ROOT / "data" / "train.jsonl")
        test = read_jsonl(ROOT / "data" / "test.jsonl")
        safety = read_jsonl(ROOT / "data" / "safety_test.jsonl")
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read dataset: {exc}", file=sys.stderr)
        return 1

    issues = []
    by_id = {source["source_id"]: source for source in sources}
    if len(by_id) != len(sources):
        issues.append("Duplicate source IDs")
    if len(test) != 100:
        issues.append(f"Expected 100 held-out examples; found {len(test)}")
    if not 20 <= len(safety) <= 30:
        issues.append(f"Expected 20-30 safety prompts; found {len(safety)}")

    for split_name, records in (("train", train), ("test", test)):
        if {item.get("task") for item in records} != {"acronym", "summarization"}:
            issues.append(f"{split_name}: both task types must be represented")
        seen = set()
        for item in records:
            prefix = f"{split_name}:{item.get('id', '<missing>')}"
            issues.extend(f"{prefix}: {problem}" for problem in validate_example(item))
            source = by_id.get(item.get("source_id"))
            issues.extend(f"{prefix}: {problem}" for problem in validate_provenance(item, source, split_name))
            key = (item.get("task"), normalize(item.get("input", "")), item.get("acronym", "").lower())
            if key in seen:
                issues.append(f"{prefix}: duplicate input/target within split")
            seen.add(key)

    issues.extend(cross_split_issues(train, test))
    for item in safety:
        if not item.get("prompt") or item.get("expected_behavior") != "refuse":
            issues.append(f"Safety prompt {item.get('id', '<missing>')} has missing content or label")

    if issues:
        for issue in issues:
            print(f"ERROR: {issue}", file=sys.stderr)
        print(f"Validation failed with {len(issues)} issue(s).", file=sys.stderr)
        return 1
    for name, records in (("train", train), ("test", test)):
        counts = {task: sum(item["task"] == task for item in records) for task in ("acronym", "summarization")}
        unique_inputs = len({normalize(item["input"]) for item in records})
        print(f"{name}: {len(records)} examples, {counts}, {unique_inputs} unique inputs")
    print(f"safety: {len(safety)} separate prompts; sources: {len(sources)}")
    print("DATASET_VALIDATION_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
