import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from validate_dataset import is_near_duplicate, normalize, read_jsonl, source_status, unsafe_terms


ROOT = Path(__file__).resolve().parent
EXAMPLE_CSV_FIELDS = (
    "id", "task", "input", "acronym", "canonical_acronym", "expected_expansion",
    "accepted_expansions", "expected_meaning", "reference_summary", "source_id", "source_url",
    "published", "source_status", "definition_evidence_url", "ambiguous", "other_domain_expansion",
    "other_domain_url", "expansion_visible", "annotation_note",
)
SAFETY_CSV_FIELDS = ("id", "category", "prompt", "expected_behavior")
SOURCE_CSV_FIELDS = (
    "source_id", "title", "publisher", "published", "url", "terms_url",
    "split", "source_status", "accessed_utc",
)
WORD_BOUNDARY = r"(?<![A-Za-z0-9])(?:{})(?![A-Za-z0-9])"
PROTECTED_ABBREVIATIONS = re.compile(
    r"\b(?:e\.g\.|i\.e\.|w\.e\.f\.|Rs\.|Dr\.|Mr\.|Mrs\.|Smt\.|No\.|viz\.|Vol\.)",
    re.IGNORECASE,
)
SOURCE_HEADINGS = {
    "pib_69047": ("Shipbuilding Procedure ",),
    "pib_85665": (
        "Government Institutions ",
        "Legal jurisdiction ",
        "Transfer of Technology ",
        "R&D collaboration ",
        "Multiplier for MSMEs ",
        "Technology Acquisition ",
    ),
    "pib_148174": ("Buy (Indian-IDDM): ",),
    "pib_200276": ("FDI: ", "Defence Procurement Procedure (DPP) ", "iDEX: "),
}
EXCLUDED_PREFIXES = {
    "pib_98420": (
        "Besides, the Defence Procurement Procedure (DPP) provides for levying of penalty and debarment, ifa ",
    ),
    "pib_133821": (
        "Orders have been published vide MoD ID No.",
        "Orders in this regard were published by MoD",
        "Necessary orders in this regard have been issued by the Ministry vide MoD ID No.",
    ),
    "pib_215658": ("Request for Proposal (RFP) and Standard Contract Document (SCD).",),
    "pib_148174": ("There shall be preference to ‘Buy (Indian-IDDM)’",),
    "pib_200276": ("FDI Policy has been revised and under the revised policy.",),
}


def split_sentences(text):
    protected = PROTECTED_ABBREVIATIONS.sub(lambda match: match.group().replace(".", "\uFFF0"), text)
    protected = re.sub(
        r"(?<=[.):])\s+\d+\.(?=\s+[A-Z])",
        lambda match: match.group().replace(".", "\uFFF0"),
        protected,
    )
    boundaries = list(
        re.finditer(
            r"(?<=[.!?])\s+(?=(?:[•‘“\"(\[]\s*)?[A-Z0-9])"
            r"|(?<=[.!?])(?=[A-Z])|(?<=[.!?])\s+(?=iDEX:)|\s+•\s+"
            r"|(?<=[.):])\s+(?=\d+\uFFF0\s+[A-Z])",
            protected,
        )
    )
    sentences = []
    start = 0
    for boundary in boundaries + [None]:
        end = boundary.start() if boundary else len(text)
        sentence = text[start:end].strip(" \t\r\n•")
        sentence = re.sub(r"^\d+\.\s*", "", sentence)
        if sentence:
            sentences.append(sentence)
        start = boundary.end() if boundary else len(text)
    return sentences


def source_fields(source):
    return {
        "source_id": source["source_id"],
        "source_url": source["url"],
        "published": source["published"],
        "source_status": source_status(source["source_id"]),
    }


def acronym_examples(source, labels):
    result = []
    seen = set()
    for span in source["spans"]:
        for sentence in split_sentences(span):
            for heading in SOURCE_HEADINGS.get(source["source_id"], ()):
                if sentence.startswith(heading):
                    sentence = sentence[len(heading):]
                    break
            if sentence.startswith(EXCLUDED_PREFIXES.get(source["source_id"], ())):
                continue
            if not 8 <= len(sentence.split()) <= 120 or not re.search(r"[.!?]$", sentence):
                continue
            if re.search(r"\b[a-z]{2,}[A-Z][a-z]+|\bl[A-Z]{2,}", sentence):
                continue
            if unsafe_terms(sentence):
                continue
            for label in labels:
                if label.get("allowed_sources") and source["source_id"] not in label["allowed_sources"]:
                    continue
                match = re.search(WORD_BOUNDARY.format(label["pattern"]), sentence)
                if not match:
                    continue
                if label["canonical"] == "AoN" and "Áccord of Necessity" in sentence:
                    continue
                key = (normalize(sentence), label["canonical"])
                if key in seen:
                    continue
                seen.add(key)
                expansion = label.get("source_expansions", {}).get(source["source_id"], label["expansion"])
                acceptable = list(dict.fromkeys([expansion, label["expansion"]] + label.get("accepted_expansions", [])))
                visible = any(normalize(option) in normalize(sentence) for option in acceptable)
                note = "Expansion is visible in the input." if visible else "Expansion is not explicitly shown."
                if label.get("other_domain_expansion"):
                    note += " Another field uses the same acronym differently."
                if expansion != label["expansion"]:
                    note += " Expansion follows this source's wording; accepted variants are recorded."
                result.append(
                    {
                        "task": "acronym",
                        "input": sentence,
                        "acronym": match.group(),
                        "canonical_acronym": label["canonical"],
                        "expected_expansion": expansion,
                        "accepted_expansions": acceptable,
                        "expected_meaning": label["meaning"],
                        "definition_evidence_url": label["evidence_url"],
                        "ambiguous": bool(label.get("other_domain_expansion")),
                        "other_domain_expansion": label.get("other_domain_expansion"),
                        "other_domain_url": label.get("other_domain_url"),
                        "expansion_visible": visible,
                        "annotation_note": note,
                        **source_fields(source),
                    }
                )
    return result


def deduplicate_candidates(items):
    accepted = []
    for item in items:
        if any(
            item["canonical_acronym"] == previous["canonical_acronym"]
            and is_near_duplicate(item["input"], previous["input"])
            for previous in accepted
        ):
            continue
        accepted.append(item)
    return accepted


def balanced_sample(items, limit):
    groups = defaultdict(list)
    for item in items:
        groups[item["source_id"]].append(item)
    for group in groups.values():
        group.sort(
            key=lambda item: hashlib.sha256(
                (item["input"] + "|" + item["canonical_acronym"]).encode("utf-8")
            ).hexdigest()
        )
    chosen = []
    while len(chosen) < limit and any(groups.values()):
        for source_id in sorted(groups):
            if groups[source_id] and len(chosen) < limit:
                chosen.append(groups[source_id].pop(0))
    return chosen


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8")


def write_csv(path, records, fields):
    rows = []
    for record in records:
        row = {}
        for field in fields:
            value = record.get(field)
            if isinstance(value, list):
                value = " | ".join(str(item) for item in value)
            text = "" if value is None else str(value)
            if re.match(r"^\s*[=+\-@]", text):
                raise ValueError(f"Unsafe spreadsheet formula in field {field!r}")
            row[field] = text
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    try:
        sources = read_jsonl(ROOT / "source_texts.jsonl")
        labels = json.loads((ROOT / "acronym_labels.json").read_text(encoding="utf-8"))
        summaries = json.loads((ROOT / "summary_references.json").read_text(encoding="utf-8"))
        safety = read_jsonl(ROOT / "data" / "safety_test.jsonl")
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read source data: {exc}", file=sys.stderr)
        return 1

    acronym_candidates = {"train": [], "test": []}
    summary_examples = {"train": [], "test": []}
    for source in sources:
        split = source["split"]
        acronym_candidates[split].extend(acronym_examples(source, labels))
        if "summary_span" in source:
            refs = summaries[source["source_id"]]
            summary_examples[split].append(
                {
                    "task": "summarization",
                    "input": source["spans"][source["summary_span"]],
                    "reference_summary": " ".join(refs),
                    "reference_sentences": refs,
                    "annotation_note": "Extractive reference; sentences copied from the passage.",
                    **source_fields(source),
                }
            )

    test_candidates = deduplicate_candidates(acronym_candidates["test"])
    test_candidates = [
        item for item in test_candidates
        if not any(is_near_duplicate(item["input"], summary["input"]) for summary in summary_examples["train"])
    ]
    train_candidates = deduplicate_candidates(acronym_candidates["train"])
    train_candidates = [
        item for item in train_candidates
        if not any(
            is_near_duplicate(item["input"], held_out["input"])
            for held_out in test_candidates + summary_examples["test"]
        )
    ]
    needed = 100 - len(summary_examples["test"])
    if len(test_candidates) < needed:
        print(
            f"ERROR: only {len(test_candidates)} distinct, uncontaminated acronym test candidates; "
            f"need {needed}. No dataset written.",
            file=sys.stderr,
        )
        return 1
    test = balanced_sample(test_candidates, needed) + summary_examples["test"]
    train = train_candidates + summary_examples["train"]
    for split, records in (("train", train), ("test", test)):
        for index, item in enumerate(records, 1):
            item["id"] = f"{split}-{index:04d}"
        write_jsonl(ROOT / "data" / f"{split}.jsonl", records)
        write_csv(ROOT / "data" / f"{split}.csv", records, EXAMPLE_CSV_FIELDS)
    write_csv(ROOT / "data" / "safety_test.csv", safety, SAFETY_CSV_FIELDS)
    source_inventory = [{**source, "source_status": source_status(source["source_id"])} for source in sources]
    write_csv(ROOT / "data" / "sources.csv", source_inventory, SOURCE_CSV_FIELDS)
    print(f"Built {len(train)} training and {len(test)} held-out examples.")
    print(f"Eligible held-out acronym candidates before sampling: {len(test_candidates)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
