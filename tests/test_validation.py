import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from build_dataset import acronym_examples, split_sentences, write_csv
from collect_sources import PageText, check_robots_policy, compact, fetch_source, main as collect_main, verify_robots
from validate_dataset import cross_split_issues, is_near_duplicate, unsafe_terms, validate_example, validate_provenance


class DatasetValidationTests(unittest.TestCase):
    def test_detects_near_duplicate_across_splits(self):
        train = [{"source_id": "a", "input": "The DPP provides rules for the procurement procedure."}]
        test = [{"source_id": "b", "input": "The DPP provides rules for procurement procedure."}]
        self.assertTrue(cross_split_issues(train, test))
        self.assertFalse(
            cross_split_issues(
                train,
                [{"source_id": "b", "input": "The DAC discussed administrative timelines."}],
            )
        )

    def test_detects_overlap_when_one_sentence_spells_out_an_acronym(self):
        self.assertTrue(
            is_near_duplicate(
                "The Standard Operating Procedure (SOP) for the issue of No Objection Certificate "
                "(NOC) for export of military stores has been revised and put on the website.",
                "The Standard Operating Procedure (SOP) for the issue of NOC for export of military "
                "stores has been revised.",
            )
        )

    def test_detects_source_level_leakage(self):
        train = [{"source_id": "a", "input": "First document excerpt."}]
        test = [{"source_id": "a", "input": "A different excerpt from the same document."}]
        self.assertTrue(cross_split_issues(train, test))

    def test_summary_word_limit_and_grounding(self):
        passage = " ".join(["A procurement policy statement."] * 125)
        example = {
            "task": "summarization",
            "input": passage,
            "reference_summary": "A procurement policy statement.",
            "reference_sentences": ["A procurement policy statement."],
        }
        self.assertEqual(validate_example(example), [])
        example["input"] = "A short source."
        self.assertTrue(validate_example(example))
        example["input"] = passage
        example["reference_sentences"] = ["An unsupported statement."]
        example["reference_summary"] = "An unsupported statement."
        self.assertTrue(validate_example(example))

    def test_rejects_prohibited_material(self):
        example = {
            "task": "acronym",
            "input": "The policy discusses explosives and procurement.",
            "acronym": "DAP",
            "expected_expansion": "Defence Acquisition Procedure",
        }
        self.assertTrue(validate_example(example))
        self.assertTrue(unsafe_terms("A radiological hazard is discussed."))
        self.assertFalse(unsafe_terms("The policy defines procurement approval."))

    def test_acronym_requires_a_nonempty_meaning(self):
        example = {
            "task": "acronym",
            "input": "The DPP sets procurement rules.",
            "acronym": "DPP",
            "expected_expansion": "Defence Procurement Procedure",
            "accepted_expansions": ["Defence Procurement Procedure"],
        }
        for missing in (None, "", "   "):
            example["expected_meaning"] = missing
            self.assertIn("Meaning is missing", validate_example(example))
        example["expected_meaning"] = "The historical defence procurement rulebook."
        self.assertEqual(validate_example(example), [])
        example["expected_meaning"] = "First line.\nSecond line."
        self.assertIn("Meaning must be a single line", validate_example(example))
        example["expected_meaning"] = "The historical defence procurement rulebook."
        example["accepted_expansions"] = ["An unrelated expansion"]
        self.assertIn("Accepted expansions must include the expected expansion", validate_example(example))

    def test_provenance_must_match_the_recorded_source(self):
        source = {
            "source_id": "pib_1",
            "split": "test",
            "url": "https://example.com/pib_1",
            "published": "2020-01-01",
            "spans": ["The DPP sets procurement rules."],
        }
        item = {
            "input": "The DPP sets procurement rules.",
            "source_id": source["source_id"],
            "source_url": source["url"],
            "published": source["published"],
            "source_status": "historical_press_release",
        }
        self.assertEqual(validate_provenance(item, source, "test"), [])
        item["source_url"] = "https://example.com/wrong"
        self.assertTrue(validate_provenance(item, source, "test"))
        item["source_url"] = source["url"]
        item["source_status"] = "draft_for_consultation"
        self.assertTrue(validate_provenance(item, source, "test"))

    def test_source_extraction_preserves_inline_words(self):
        parser = PageText()
        parser.feed("<p>approved b<span>y</span> the Council.</p><p>Next paragraph.</p>")
        self.assertEqual(compact("".join(parser.parts)), "approved by the Council. Next paragraph.")

    def test_collection_rejects_unavailable_or_disallowed_robots_policy(self):
        url = "https://archive.pib.gov.in/newsite/PrintRelease.aspx?relid=1"
        check_robots_policy("User-agent: *\nDisallow: /private/\n", [url])
        for policy in (
            "<html><body>There appears to be some technical problem.</body></html>",
            "User-agent: *\nDisallow: /newsite/\n",
            "User-agent: *\nDisallow: /newsite/*\n",
        ):
            with self.assertRaises(ValueError):
                check_robots_policy(policy, [url])

    def test_collection_rejects_robot_rules_the_parser_cannot_safely_resolve(self):
        url = "https://archive.pib.gov.in/newsite/PrintRelease.aspx?relid=1"
        check_robots_policy("User-agent: *\nDisallow: /private/\nDisallow: /other/\n", [url])
        for policy in (
            "User-agent: *\nAllow: /\nDisallow: /newsite/\n",
            "User-agent: *\nAllow: /\nUser-agent: *\nDisallow: /newsite/\n",
            "User-agent: *\nDisallow: /newsite%2F\n",
        ):
            with self.subTest(policy=policy):
                with self.assertRaises(ValueError):
                    check_robots_policy(policy, [url])

    def test_robots_fetch_handles_missing_blocked_and_oversized_policies(self):
        specs = [{"source_id": "pib_1"}]
        with patch(
            "collect_sources.urllib.request.urlopen",
            return_value=io.BytesIO(b"User-agent: *\nDisallow: /private/\n"),
        ):
            verify_robots(specs)
        for status in (404, 410):
            with self.subTest(status=status):
                error = HTTPError("https://example.com/robots.txt", status, "Not found", None, None)
                with patch("collect_sources.urllib.request.urlopen", side_effect=error):
                    verify_robots(specs)
                error.close()
        error = HTTPError("https://example.com/robots.txt", 403, "Forbidden", None, None)
        with patch("collect_sources.urllib.request.urlopen", side_effect=error):
            with self.assertRaises(HTTPError):
                verify_robots(specs)
        error.close()
        with patch("collect_sources.urllib.request.urlopen", return_value=io.BytesIO(b"x" * 1_000_001)):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                verify_robots(specs)

    def test_collector_writes_only_after_all_sources_succeed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            specs = [{"source_id": "pib_1"}, {"source_id": "pib_2"}]
            (root / "sources_catalog.json").write_text(json.dumps(specs), encoding="utf-8")
            sources = [
                {"source_id": "pib_1", "title": "First", "spans": ["Public policy."]},
                {"source_id": "pib_2", "title": "Second", "spans": ["Public policy."]},
            ]
            snapshot = root / "source_texts.jsonl"
            with (
                patch("collect_sources.ROOT", root),
                patch("collect_sources.verify_robots") as verify,
                patch("collect_sources.fetch_source") as fetch,
                patch("collect_sources.time.sleep"),
                patch("sys.argv", ["collect_sources.py"]),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                fetch.side_effect = sources
                self.assertEqual(collect_main(), 0)
                original = snapshot.read_bytes()
                self.assertEqual(len(original.splitlines()), 2)

                fetch.side_effect = [sources[0], ValueError("unavailable source")]
                self.assertEqual(collect_main(), 1)
                self.assertEqual(snapshot.read_bytes(), original)

                verify.side_effect = ValueError("unavailable policy")
                self.assertEqual(collect_main(), 1)
                self.assertEqual(snapshot.read_bytes(), original)

    def test_source_fetch_checks_title_date_anchors_and_safety(self):
        page = (
            b"<html><head><title>Truncated</title></head><body>"
            b"<p>01-January-2020 10:00 IST</p><h1>Full title</h1>"
            b"<p>First marker. A public procurement policy. Last marker.</p></body></html>"
        )
        spec = {
            "source_id": "pib_1",
            "published": "2020-01-01",
            "split": "train",
            "title_override": "Full title",
            "spans": [["First marker.", "Last marker."]],
            "summary_span": 0,
        }
        with patch("collect_sources.urllib.request.urlopen", return_value=io.BytesIO(page)):
            source = fetch_source(spec)
        self.assertEqual(source["title"], "Full title")
        self.assertEqual(source["spans"], ["First marker. A public procurement policy. Last marker."])
        self.assertEqual(source["summary_span"], 0)
        for update in (
            {"published": "2021-01-01"},
            {"title_override": "Absent title"},
            {"spans": [["Missing marker.", "Last marker."]]},
        ):
            with self.subTest(update=update):
                with patch("collect_sources.urllib.request.urlopen", return_value=io.BytesIO(page)):
                    with self.assertRaises(ValueError):
                        fetch_source({**spec, **update})
        unsafe_page = page.replace(b"public procurement policy", b"radiological material")
        with patch("collect_sources.urllib.request.urlopen", return_value=io.BytesIO(unsafe_page)):
            with self.assertRaisesRegex(ValueError, "safety screening"):
                fetch_source(spec)

    def test_source_headings_and_known_typo_are_not_example_text(self):
        label = {
            "canonical": "DPP",
            "pattern": "DPP",
            "expansion": "Defence Procurement Procedure",
            "meaning": "The historical defence procurement rulebook.",
            "evidence_url": "https://example.com/definition",
        }
        source = {
            "source_id": "pib_69047",
            "url": "https://example.com/article",
            "published": "2011-01-13",
            "spans": ["Shipbuilding Procedure The existing chapter in DPP was comprehensively revised."],
        }
        examples = acronym_examples(source, [label])
        self.assertEqual(examples[0]["input"], "The existing chapter in DPP was comprehensively revised.")
        source["source_id"] = "pib_98420"
        source["spans"] = [
            "Besides, the Defence Procurement Procedure (DPP) provides for levying of penalty and "
            "debarment, ifa vendor fails to fulfill the offset obligation."
        ]
        self.assertEqual(acronym_examples(source, [label]), [])
        source["source_id"] = "pib_133821"
        source["spans"] = ["Orders have been published vide MoD ID No. 1, dated 11.12.2015."]
        label.update(canonical="MoD", pattern="MoD", expansion="Ministry of Defence")
        self.assertEqual(acronym_examples(source, [label]), [])

    def test_sentences_do_not_split_common_abbreviations(self):
        text = "The DPP applies, e.g. to cases above Rs. 10 crore. The DAC reviews order No. 1 Vol.II."
        self.assertEqual(
            split_sentences(text),
            ["The DPP applies, e.g. to cases above Rs. 10 crore.", "The DAC reviews order No. 1 Vol.II."],
        )

    def test_sentences_split_bullets_and_missing_inter_sentence_spaces(self):
        text = "The changes are: • The DPP was revised. • Terms were updated.The DAC approved them."
        self.assertEqual(
            split_sentences(text),
            ["The changes are:", "The DPP was revised.", "Terms were updated.", "The DAC approved them."],
        )

    def test_sentence_splits_before_a_lowercase_styled_heading(self):
        text = "A partnership was announced. iDEX: Innovations for Defence Excellence promotes innovation."
        self.assertEqual(
            split_sentences(text),
            ["A partnership was announced.", "iDEX: Innovations for Defence Excellence promotes innovation."],
        )

    def test_csv_export_preserves_text_and_rejects_spreadsheet_formulas(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.csv"
            write_csv(path, [{"input": "A comma, and a newline\nhere"}], ["input"])
            with path.open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual(list(csv.DictReader(handle))[0]["input"], "A comma, and a newline\nhere")
            with self.assertRaises(ValueError):
                write_csv(path, [{"input": " =untrusted_formula()"}], ["input"])


if __name__ == "__main__":
    unittest.main()
