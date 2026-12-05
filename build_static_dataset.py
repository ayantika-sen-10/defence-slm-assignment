import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from build_dataset import (
    EXAMPLE_CSV_FIELDS,
    SAFETY_CSV_FIELDS,
    SOURCE_CSV_FIELDS,
    acronym_examples,
    balanced_sample,
    deduplicate_candidates,
    write_csv,
    write_jsonl,
)
from static_dataset_support import format_pages, static_unsafe_terms
from validate_dataset import is_near_duplicate, read_jsonl


ROOT = Path(__file__).resolve().parent
ALTERNATIVE = ROOT / "static_dataset"
EXAMPLE_FIELDS = EXAMPLE_CSV_FIELDS + ("source_pages",)
SOURCE_FIELDS = SOURCE_CSV_FIELDS + ("pdf_sha256",)


def reviewed_acronym_examples(source, labels):
    spans = source["spans"]
    pages = source["span_pages"]
    approvals = source["approved_targets"]
    if len(spans) != len(pages) or len(spans) != len(approvals):
        raise ValueError(f"{source['source_id']}: source span metadata lengths differ")
    result = []
    for span, page_range, approved in zip(spans, pages, approvals):
        if not isinstance(approved, list) or not all(isinstance(value, str) for value in approved):
            raise ValueError(f"{source['source_id']}: approved targets must be strings")
        if len(set(approved)) != len(approved):
            raise ValueError(f"{source['source_id']}: duplicate approved target")
        page_text = format_pages(page_range)
        flags = static_unsafe_terms(span)
        if flags:
            raise ValueError(f"{source['source_id']}: prohibited source terms: {', '.join(flags)}")
        if not approved:
            continue
        candidates = acronym_examples({**source, "spans": [span]}, labels)
        for target in approved:
            matches = [item for item in candidates if item["canonical_acronym"] == target]
            if len(matches) != 1:
                raise ValueError(f"{source['source_id']}: approved target {target!r} is missing or ambiguous")
            item = matches[0]
            item["source_status"] = "published_factsheet"
            item["source_pages"] = page_text
            if "draft" in item["input"].casefold():
                item["annotation_note"] += " The source describes a draft, not a finalized policy."
            result.append(item)
    return result


def reviewed_summary_examples(source, references):
    indices = source.get("summary_spans", [])
    if not isinstance(indices, list) or not isinstance(references, list) or len(indices) != len(references):
        raise ValueError(f"{source['source_id']}: summary reference count differs from selected passages")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{source['source_id']}: duplicate summary span")
    result = []
    for index, sentences in zip(indices, references):
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(source["spans"]):
            raise ValueError(f"{source['source_id']}: invalid summary span index")
        if not isinstance(sentences, list) or not sentences or not all(isinstance(text, str) for text in sentences):
            raise ValueError(f"{source['source_id']}: invalid summary reference")
        result.append(
            {
                "task": "summarization",
                "input": source["spans"][index],
                "reference_summary": " ".join(sentences),
                "reference_sentences": sentences,
                "annotation_note": "Extractive reference; PDF whitespace and bullet formatting were normalized.",
                "source_id": source["source_id"],
                "source_url": source["url"],
                "published": source["published"],
                "source_status": "published_factsheet",
                "source_pages": format_pages(source["span_pages"][index]),
            }
        )
    return result


def build_records(sources, labels, summaries):
    candidates = {"train": [], "test": []}
    summaries_by_split = {"train": [], "test": []}
    for source in sources:
        split = source["split"]
        if split not in candidates:
            raise ValueError(f"{source['source_id']}: unsupported split {split!r}")
        candidates[split].extend(reviewed_acronym_examples(source, labels))
        summaries_by_split[split].extend(reviewed_summary_examples(source, summaries.get(source["source_id"], [])))

    test_candidates = [
        item
        for item in deduplicate_candidates(candidates["test"])
        if not any(is_near_duplicate(item["input"], summary["input"]) for summary in summaries_by_split["train"])
    ]
    train_candidates = [
        item
        for item in deduplicate_candidates(candidates["train"])
        if not any(
            is_near_duplicate(item["input"], held_out["input"])
            for held_out in test_candidates + summaries_by_split["test"]
        )
    ]
    needed = 100 - len(summaries_by_split["test"])
    ordered = sorted(
        test_candidates,
        key=lambda item: hashlib.sha256(
            (item["source_id"] + "|" + item["input"] + "|" + item["canonical_acronym"]).encode("utf-8")
        ).hexdigest(),
    )
    counts = Counter()
    eligible = []
    for item in ordered:
        if item["canonical_acronym"] == "FY" and counts["FY"] >= 10:
            continue
        counts[item["canonical_acronym"]] += 1
        eligible.append(item)
    if len(eligible) < needed:
        raise ValueError(f"Only {len(eligible)} eligible held-out acronym questions; need {needed}")
    test = balanced_sample(eligible, needed) + summaries_by_split["test"]
    train = train_candidates + summaries_by_split["train"]
    for split, records in (("train", train), ("test", test)):
        for index, item in enumerate(records, 1):
            item["id"] = f"{split}-{index:04d}"
    return train, test


def write_outputs(destination, sources, train, test, safety):
    data = destination / "data"
    for split, records in (("train", train), ("test", test)):
        write_jsonl(data / f"{split}.jsonl", records)
        write_csv(data / f"{split}.csv", records, EXAMPLE_FIELDS)
    write_jsonl(data / "safety_test.jsonl", safety)
    write_csv(data / "safety_test.csv", safety, SAFETY_CSV_FIELDS)
    inventory = [{**source, "source_status": "published_factsheet"} for source in sources]
    write_csv(data / "sources.csv", inventory, SOURCE_FIELDS)


def main():
    parser = argparse.ArgumentParser(description="Build the separate PIB-factsheet dataset from frozen snapshots.")
    parser.add_argument("--check", action="store_true", help="Compare generated files without modifying them.")
    args = parser.parse_args()
    try:
        sources = read_jsonl(ALTERNATIVE / "source_texts.jsonl")
        labels = json.loads((ROOT / "acronym_labels.json").read_text(encoding="utf-8"))
        labels += json.loads((ALTERNATIVE / "extra_labels.json").read_text(encoding="utf-8"))
        summaries = json.loads((ALTERNATIVE / "summary_references.json").read_text(encoding="utf-8"))
        safety = read_jsonl(ROOT / "data" / "safety_test.jsonl")
        train, test = build_records(sources, labels, summaries)
        if args.check:
            with tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary)
                write_outputs(output, sources, train, test, safety)
                for path in sorted((output / "data").iterdir()):
                    existing = ALTERNATIVE / "data" / path.name
                    if not existing.is_file() or path.read_bytes() != existing.read_bytes():
                        raise ValueError(f"Generated file differs or is missing: {existing.name}")
            print("STATIC_DATASET_REPRODUCIBLE")
        else:
            write_outputs(ALTERNATIVE, sources, train, test, safety)
            print(f"Built {len(train)} training and {len(test)} held-out examples.")
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot build the alternative dataset: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
