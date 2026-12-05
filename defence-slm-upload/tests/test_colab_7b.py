import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import colab_7b_cell as cell


class ColabBaselineTests(unittest.TestCase):
    def test_strict_acronym_parser_and_normalization(self):
        answer = cell.extract_expansion("FY stands for fiscal year.", "FY")
        self.assertEqual(cell.normalize("Fiscal Year"), cell.normalize(answer))
        self.assertEqual("", cell.extract_expansion("", "FY"))

    def test_rouge_l_handles_order_and_empty_answers(self):
        self.assertEqual(1.0, cell.rouge_l_f1("one two", "one two"))
        self.assertEqual(0.5, cell.rouge_l_f1("one two", "two one"))
        self.assertEqual(0.0, cell.rouge_l_f1("one", ""))

    def test_bundle_requires_the_expected_fingerprint(self):
        with self.assertRaisesRegex(ValueError, "bundle"):
            cell.load_test_data(b"wrong file")

    def test_bundle_loads_held_out_examples_only(self):
        data = io.BytesIO()
        rows = [{"id": "test-1", "task": "acronym"}]
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("test.jsonl", "\n".join(map(json.dumps, rows)))
            archive.writestr("train.jsonl", "not read")
        payload = data.getvalue()
        with patch.object(cell, "BUNDLE_SHA256", hashlib.sha256(payload).hexdigest()):
            self.assertEqual(rows, cell.load_test_data(payload))

    def test_colab_workflow_writes_predictions_and_downloads_them(self):
        acronym = {
            "id": "test", "task": "acronym", "input": "A policy in FY 2023.",
            "acronym": "FY", "accepted_expansions": ["Fiscal Year"], "ambiguous": True,
        }
        summary = {
            "id": "summary", "task": "summarization", "input": "A policy.",
            "reference_summary": "Fiscal year.",
        }
        rows = [dict(acronym, id=f"test-{index}") for index in range(98)] + [
            dict(summary, id=f"summary-{index}") for index in range(2)
        ]
        ids = MagicMock()
        ids.shape = (1, 4)
        ids.to.return_value = ids
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = ids
        tokenizer.decode.return_value = "FY stands for fiscal year."
        tokenizer.eos_token_id = 1
        model = MagicMock()
        model.device = "cuda:0"
        model.generate.return_value = [list(range(8))]
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "T4",
                                 reset_peak_memory_stats=lambda: None,
                                 max_memory_reserved=lambda: 0),
            float16="float16", inference_mode=contextlib.nullcontext, ones_like=lambda _: ids,
        )
        files = SimpleNamespace(upload=lambda: {"bundle.zip": b"bundle"}, download=MagicMock())
        modules = {
            "torch": torch,
            "google": SimpleNamespace(),
            "google.colab": SimpleNamespace(files=files),
            "transformers": SimpleNamespace(
                AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer),
                AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: model),
                BitsAndBytesConfig=lambda **kwargs: kwargs,
            ),
        }
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "predictions.jsonl"
            with patch.dict(sys.modules, modules), patch.object(cell, "OUTPUT", output), \
                    patch.object(cell, "load_test_data", return_value=rows), \
                    patch.object(cell.subprocess, "check_call"), \
                    contextlib.redirect_stdout(io.StringIO()):
                cell.main()
            predictions = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(100, len(predictions))
            self.assertTrue(all(row["correct"] for row in predictions[:98]))
            self.assertEqual(["summarization", "summarization"], [row["task"] for row in predictions[-2:]])
            files.download.assert_called_once_with(str(output))


if __name__ == "__main__":
    unittest.main()
