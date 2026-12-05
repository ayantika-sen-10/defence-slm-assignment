import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_static_dataset import reviewed_acronym_examples, reviewed_summary_examples
from static_dataset_support import format_pages, normalize_pdf_text, static_unsafe_terms
from validate_static_dataset import validate_policy, validate_static_provenance


class StaticDatasetTests(unittest.TestCase):
    def setUp(self):
        self.source = {
            "source_id": "static_example",
            "published": "2025-01-01",
            "url": "https://static.pib.gov.in/example.pdf",
            "split": "test",
            "spans": [
                "The Ministry of Defence (MoD) supports MSMEs in domestic procurement."
            ],
            "span_pages": [[2, 2]],
            "approved_targets": [["MoD"]],
        }
        self.labels = [
            {
                "canonical": "MoD",
                "pattern": "MoD",
                "expansion": "Ministry of Defence",
                "meaning": "The government ministry responsible for defence administration.",
                "evidence_url": "https://example.gov.in/mod",
            },
            {
                "canonical": "MSME",
                "pattern": "MSMEs?",
                "expansion": "Micro, Small and Medium Enterprises",
                "meaning": "Businesses classified as micro, small or medium enterprises.",
                "evidence_url": "https://example.gov.in/msme",
            },
        ]

    def test_only_reviewed_targets_are_emitted_with_page_provenance(self):
        examples = reviewed_acronym_examples(self.source, self.labels)
        self.assertEqual(["MoD"], [item["canonical_acronym"] for item in examples])
        self.assertEqual("2", examples[0]["source_pages"])
        self.assertEqual("published_factsheet", examples[0]["source_status"])

    def test_missing_reviewed_target_fails_explicitly(self):
        self.source["approved_targets"] = [["MoD", "UNKNOWN"]]
        with self.assertRaisesRegex(ValueError, "approved target"):
            reviewed_acronym_examples(self.source, self.labels)

    def test_duplicate_approved_target_fails_explicitly(self):
        self.source["approved_targets"] = [["MoD", "MoD"]]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            reviewed_acronym_examples(self.source, self.labels)

    def test_multiple_summary_passages_keep_their_own_pages_and_references(self):
        self.source["spans"] += ["First summary passage.", "Second summary passage."]
        self.source["span_pages"] += [[3, 4], [5, 6]]
        self.source["approved_targets"] += [[], []]
        self.source["summary_spans"] = [1, 2]
        examples = reviewed_summary_examples(
            self.source, [["First summary passage."], ["Second summary passage."]]
        )
        self.assertEqual(["3-4", "5-6"], [item["source_pages"] for item in examples])
        self.assertEqual("Second summary passage.", examples[1]["reference_summary"])

    def test_missing_summary_reference_fails_explicitly(self):
        self.source["summary_spans"] = [0]
        with self.assertRaisesRegex(ValueError, "summary reference"):
            reviewed_summary_examples(self.source, [])

    def test_summary_rejects_duplicate_or_invalid_passage_indices(self):
        self.source["summary_spans"] = [0, 0]
        with self.assertRaisesRegex(ValueError, "duplicate summary"):
            reviewed_summary_examples(self.source, [["one"], ["two"]])
        self.source["summary_spans"] = [1]
        with self.assertRaisesRegex(ValueError, "invalid summary span"):
            reviewed_summary_examples(self.source, [["one"]])

    def test_pdf_bullet_normalization_preserves_words(self):
        self.assertEqual(
            "First point. • Second point. • Third point.",
            normalize_pdf_text("First point. \uf076 Second point. \u2756 Third point."),
        )

    def test_invalid_page_ranges_fail_explicitly(self):
        for pages in ([0, 1], [2, 1], [True, 2], [1]):
            with self.subTest(pages=pages), self.assertRaisesRegex(ValueError, "page range"):
                format_pages(pages)

    def test_safety_filter_has_positive_and_negative_controls(self):
        self.assertTrue(static_unsafe_terms("Details of an IC-814 hijacking."))
        self.assertTrue(static_unsafe_terms("Procurement of artillery guns."))
        self.assertTrue(static_unsafe_terms("High-altitude operational capabilities."))
        self.assertTrue(static_unsafe_terms("Prachand missions."))
        self.assertTrue(static_unsafe_terms("Maintenance of RPAs."))
        self.assertEqual([], static_unsafe_terms("Domestic defence procurement supports MSMEs."))

    def test_provenance_checks_source_and_page(self):
        item = reviewed_acronym_examples(self.source, self.labels)[0]
        self.assertEqual([], validate_static_provenance(item, self.source, "test"))
        item["source_pages"] = "9"
        self.assertTrue(validate_static_provenance(item, self.source, "test"))

    def test_provenance_rejects_missing_or_wrong_split(self):
        item = reviewed_acronym_examples(self.source, self.labels)[0]
        self.assertTrue(validate_static_provenance(item, None, "test"))
        self.assertTrue(validate_static_provenance(item, self.source, "train"))

    def test_provenance_rejects_a_target_not_approved_for_the_span(self):
        item = reviewed_acronym_examples(self.source, self.labels)[0]
        item["acronym"] = "MSMEs"
        item["canonical_acronym"] = "MSME"
        self.assertTrue(validate_static_provenance(item, self.source, "test"))

    def test_provenance_rejects_an_unselected_summary_span(self):
        self.source["summary_spans"] = []
        item = reviewed_acronym_examples(self.source, self.labels)[0]
        item["task"] = "summarization"
        self.assertTrue(validate_static_provenance(item, self.source, "test"))

    def test_policy_requires_a_recorded_404_and_valid_fingerprint(self):
        policy = {
            "url": "https://static.pib.gov.in/robots.txt",
            "http_status": 404,
            "body_sha256": "a" * 64,
            "checked_utc": "2026-01-01T00:00:00+00:00",
        }
        source = {
            "source_id": "sample",
            "url": "https://static.pib.gov.in/sample.pdf",
            "pdf_sha256": "b" * 64,
            "accessed_utc": "2026-01-02T00:00:00+00:00",
        }
        self.assertEqual([], validate_policy([source], policy))
        bad_policy = {**policy, "http_status": 403, "body_sha256": "invalid"}
        self.assertGreaterEqual(len(validate_policy([source], bad_policy)), 2)
        bad_source = {**source, "url": "https://other.example/sample.pdf", "pdf_sha256": "invalid"}
        self.assertGreaterEqual(len(validate_policy([bad_source], policy)), 2)

    def test_policy_check_must_precede_each_source_download(self):
        policy = {
            "url": "https://static.pib.gov.in/robots.txt",
            "http_status": 404,
            "body_sha256": "a" * 64,
            "checked_utc": "2026-01-02T00:00:00+00:00",
        }
        source = {
            "source_id": "sample",
            "url": "https://static.pib.gov.in/sample.pdf",
            "pdf_sha256": "b" * 64,
            "accessed_utc": "2026-01-01T00:00:00+00:00",
        }
        self.assertTrue(validate_policy([source], policy))
        self.assertTrue(validate_policy([source], {**policy, "checked_utc": "invalid"}))


if __name__ == "__main__":
    unittest.main()
