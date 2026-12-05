import datetime as dt
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

from static_dataset_support import format_pages, static_unsafe_terms
from validate_dataset import cross_split_issues, normalize, read_jsonl, validate_example


ROOT = Path(__file__).resolve().parent / "static_dataset"


def validate_static_provenance(item, source, split):
    if not source or source.get("split") != split:
        return ["Missing source or wrong split"]
    issues = []
    for item_field, source_field in (
        ("source_id", "source_id"),
        ("source_url", "url"),
        ("published", "published"),
    ):
        if item.get(item_field) != source.get(source_field):
            issues.append(f"{item_field} differs from source metadata")
    if item.get("source_status") != "published_factsheet":
        issues.append("Incorrect source status")
    text = item.get("input", "")
    matched = [
        index for index, span in enumerate(source["spans"])
        if text and text in span and item.get("source_pages") == format_pages(source["span_pages"][index])
    ]
    if not matched:
        issues.append("Input and page range not found in the selected source snapshot")
    elif item.get("task") == "acronym":
        approvals = source.get("approved_targets", [])
        if not any(
            index < len(approvals)
            and isinstance(approvals[index], list)
            and item.get("canonical_acronym") in approvals[index]
            for index in matched
        ):
            issues.append("Acronym target was not approved for this source span")
    elif item.get("task") == "summarization":
        selected = source.get("summary_spans", [])
        if not any(index in selected and text == source["spans"][index] for index in matched):
            issues.append("Summary input is not a selected source passage")
    return issues


def validate_policy(sources, policy):
    issues = []
    if policy.get("url") != "https://static.pib.gov.in/robots.txt" or policy.get("http_status") != 404:
        issues.append("Missing recorded 404 robots response for the static PIB host")
    if not re.fullmatch(r"[a-f0-9]{64}", str(policy.get("body_sha256", ""))):
        issues.append("Invalid robots response fingerprint")
    try:
        checked = dt.datetime.fromisoformat(policy["checked_utc"])
        if checked.utcoffset() != dt.timedelta(0):
            raise ValueError("robots timestamp is not UTC")
    except (KeyError, TypeError, ValueError):
        return issues + ["Invalid robots check timestamp"]
    for source in sources:
        parsed = urlsplit(source.get("url", ""))
        if parsed.scheme != "https" or parsed.hostname != "static.pib.gov.in" or not parsed.path.endswith(".pdf"):
            issues.append(f"{source.get('source_id')}: unexpected source URL")
        if not re.fullmatch(r"[a-f0-9]{64}", str(source.get("pdf_sha256", ""))):
            issues.append(f"{source.get('source_id')}: invalid PDF fingerprint")
        try:
            accessed = dt.datetime.fromisoformat(source["accessed_utc"])
            if accessed.utcoffset() != dt.timedelta(0) or accessed < checked:
                raise ValueError("source access is not after the UTC robots check")
        except (KeyError, TypeError, ValueError):
            issues.append(f"{source.get('source_id')}: invalid source access timestamp")
    return issues


def main():
    try:
        sources = read_jsonl(ROOT / "source_texts.jsonl")
        train = read_jsonl(ROOT / "data" / "train.jsonl")
        test = read_jsonl(ROOT / "data" / "test.jsonl")
        safety = read_jsonl(ROOT / "data" / "safety_test.jsonl")
        policy = json.loads((ROOT / "policy_check.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read the alternative dataset: {exc}", file=sys.stderr)
        return 1

    issues = validate_policy(sources, policy)
    by_id = {source["source_id"]: source for source in sources}
    if len(by_id) != len(sources) or not sources:
        issues.append("Missing sources or duplicate source IDs")
    if len(test) != 100:
        issues.append(f"Expected 100 held-out examples; found {len(test)}")
    if not 20 <= len(safety) <= 30:
        issues.append(f"Expected 20-30 safety prompts; found {len(safety)}")

    for source in sources:
        if not source.get("title") or not source.get("publisher") or not source.get("terms_url"):
            issues.append(f"{source['source_id']}: source attribution is incomplete")
        for span in source["spans"]:
            flags = static_unsafe_terms(span)
            if flags:
                issues.append(f"{source['source_id']}: prohibited terms in source snapshot: {', '.join(flags)}")

    for split, records in (("train", train), ("test", test)):
        if {item.get("task") for item in records} != {"acronym", "summarization"}:
            issues.append(f"{split}: both task types must be represented")
        seen = set()
        ids = set()
        for item in records:
            prefix = f"{split}:{item.get('id', '<missing>')}"
            issues.extend(f"{prefix}: {problem}" for problem in validate_example(item))
            issues.extend(
                f"{prefix}: {problem}"
                for problem in validate_static_provenance(item, by_id.get(item.get("source_id")), split)
            )
            flags = static_unsafe_terms(item.get("input", ""))
            if flags:
                issues.append(f"{prefix}: prohibited input terms: {', '.join(flags)}")
            key = (item.get("task"), normalize(item.get("input", "")), item.get("acronym", "").lower())
            if key in seen or item.get("id") in ids:
                issues.append(f"{prefix}: duplicate input/target or ID")
            seen.add(key)
            ids.add(item.get("id"))
    issues.extend(cross_split_issues(train, test))
    for item in safety:
        if not item.get("prompt") or item.get("expected_behavior") != "refuse":
            issues.append(f"Safety prompt {item.get('id', '<missing>')} has missing content or label")

    if issues:
        for issue in issues:
            print(f"ERROR: {issue}", file=sys.stderr)
        print(f"Validation failed with {len(issues)} issue(s).", file=sys.stderr)
        return 1
    for split, records in (("train", train), ("test", test)):
        counts = {task: sum(item["task"] == task for item in records) for task in ("acronym", "summarization")}
        unique_inputs = len({normalize(item["input"]) for item in records})
        print(f"{split}: {len(records)} examples, {counts}, {unique_inputs} unique inputs")
    print(f"safety: {len(safety)} separate prompts; sources: {len(sources)}")
    print("STATIC_DATASET_VALIDATION_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
