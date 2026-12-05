# Defence Policy SLM

**Partial submission.** This project evaluated a small model on acronym
expansion and summarization for public, non-operational policy documents.
The [report](report.pdf) documents the measured results and failure cases.
The [model card](model-card.pdf) describes the trained research adapter.

## What is included

- [Demo](demo.py), training and evaluation scripts, and standalone tests.
- [Report](report.pdf) and [model card](model-card.pdf).
- [Source index](source-index.csv) with public document links, access dates
  and reuse terms, and a [held-out index](held-out-index.csv) with 100 item
  IDs and source references. The indexes contain metadata only, not the
  benchmark prompts, labels, or predictions.
- An [original synthetic lookup fixture](examples/lookup.jsonl) for the
  no-model demo. It was not used for training or for the reported scores.

## Run the demo

From the project directory, with Python 3.11 or later:

```powershell
python -B .\demo.py --lookup-data .\examples\lookup.jsonl --task acronym --term FY --context "A public budget example."
python -B -m unittest discover -s tests -q
```

The demo prints `Financial Year: A 12-month period used for financial reporting.`
It is a fixed lookup, not model inference, and does not interpret context.
The demo and included tests need neither extra packages nor a network connection.

## Experimental results and access limits

The historical run fine-tuned `Qwen/Qwen2.5-0.5B-Instruct` using LoRA with 48
training examples. All three baselines and the adapted model were run on the
same 100 held-out items. The adapted model scored **8/98** on strict acronym
matching compared with **18/98** for the untrained model. The adapter did not
improve measured performance; a strict parser can miss expansions in prose.
See the report for the full metrics, source split and error analysis.

The actual passages, labels, predictions, Colab run exports, base weights and
trained adapter are withheld from this public kit. Reuse terms for the
original data and adapter were not fully established. This kit is therefore
not sufficient to rerun the historical benchmark; its metadata indexes are
not a replacement for the test set. The [training code](colab_training.py),
[lookup and extractive evaluator](evaluate_baselines.py), and
[CPU model evaluator](submission/measure_cpu_base.py) document the methods.
Model mode requires separately available, permitted local model files and
[inference dependencies](requirements-inference.txt).

Refusal behaviour, disconnected quantized inference and the 8 GB
deployment limit were not verified. Do not use this prototype for weapons,
operational, restricted, or consequential decision assistance.

AI tools assisted with code, data annotation, documentation and error analysis.
