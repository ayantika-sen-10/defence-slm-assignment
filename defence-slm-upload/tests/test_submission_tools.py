import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from demo import load_local_adapter, lookup_acronym, main
from evaluate_baselines import rouge_l_f1, truncate_words


class SubmissionToolTests(unittest.TestCase):
    def run_explicit_lookup(self, loader):
        labels = Path("examples") / "lookup.jsonl"
        out, err = io.StringIO(), io.StringIO()
        with patch("demo.load_training_rows", loader), redirect_stdout(out), redirect_stderr(err):
            code = main([
                "--task", "acronym", "--term", "FY", "--context", "A fictional budget example.",
                "--lookup-data", str(labels),
            ])
        loader.assert_called_once_with(labels)
        return code, out.getvalue(), err.getvalue()

    def test_lookup_cli_uses_explicit_local_labels(self):
        loader = Mock(return_value=[{
            "task": "acronym", "acronym": "FY", "canonical_acronym": "FY",
            "expected_expansion": "Financial Year", "expected_meaning": "A 12-month accounting period.",
        }])
        code, out, err = self.run_explicit_lookup(loader)
        self.assertEqual(0, code)
        self.assertIn("Financial Year: A 12-month accounting period.", out)
        self.assertEqual("", err)

    def test_lookup_cli_reports_missing_local_labels(self):
        code, out, err = self.run_explicit_lookup(
            Mock(side_effect=FileNotFoundError("missing lookup file"))
        )
        self.assertNotEqual(0, code)
        self.assertEqual("", out)
        self.assertIn("missing lookup file", err)

    def test_lookup_baseline_returns_training_expansion_and_meaning(self):
        rows = [{
            "task": "acronym",
            "acronym": "FY",
            "canonical_acronym": "FY",
            "expected_expansion": "Financial Year",
            "expected_meaning": "The annual period used for financial reporting or budgeting.",
        }]
        self.assertEqual(
            "Financial Year: The annual period used for financial reporting or budgeting.",
            lookup_acronym(" fy ", rows),
        )

    def test_lookup_baseline_abstains_for_unseen_acronym(self):
        self.assertIsNone(lookup_acronym("AoN", []))

    def test_lookup_baseline_rejects_conflicting_labels(self):
        rows = [
            {"task": "acronym", "acronym": "FY", "canonical_acronym": "FY",
             "expected_expansion": "Financial Year", "expected_meaning": "Annual period."},
            {"task": "acronym", "acronym": "FY", "canonical_acronym": "FY",
             "expected_expansion": "Fiscal Year", "expected_meaning": "Annual period."},
        ]
        with self.assertRaisesRegex(ValueError, "conflicting"):
            lookup_acronym("FY", rows)

    def test_adapter_load_is_local_only(self):
        loader = Mock()
        base = object()
        directory = Path("defence_adapter").resolve()
        with (
            patch.object(Path, "is_dir", return_value=True),
            patch.object(Path, "is_file", return_value=True),
            patch.dict(sys.modules, {"peft": SimpleNamespace(PeftModel=loader)}),
        ):
            self.assertIs(loader.from_pretrained.return_value, load_local_adapter(base, directory))
        loader.from_pretrained.assert_called_once_with(base, directory, local_files_only=True)

    def test_adapter_load_rejects_a_directory_without_safetensors(self):
        loader = Mock()
        with (
            patch.object(Path, "is_dir", return_value=True),
            patch.object(Path, "is_file", return_value=False),
            patch.dict(sys.modules, {"peft": SimpleNamespace(PeftModel=loader)}),
        ):
            with self.assertRaisesRegex(FileNotFoundError, "adapter_model.safetensors"):
                load_local_adapter(object(), "not_an_extracted_adapter")
        loader.from_pretrained.assert_not_called()

    def test_extractive_baseline_is_capped_by_word_count(self):
        text = " ".join(f"w{index}" for index in range(125))
        result = truncate_words(text, 120)
        self.assertEqual(120, len(result.split()))
        self.assertEqual("w119", result.split()[-1])

    def test_rouge_l_is_exact_and_handles_no_overlap(self):
        self.assertEqual(1.0, rouge_l_f1("one two three", "one two three"))
        self.assertEqual(0.0, rouge_l_f1("one two", "three four"))


if __name__ == "__main__":
    unittest.main()
