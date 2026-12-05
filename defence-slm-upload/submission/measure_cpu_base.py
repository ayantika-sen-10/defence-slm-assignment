"""Measure local CPU inference with the base model or a LoRA adapter on held-out questions."""

import argparse
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from colab_trial import messages_for_example
from demo import load_local_adapter
from evaluate_baselines import rouge_l_f1
from validate_dataset import normalize, read_jsonl

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def extract_expansion(response, acronym):
    line = response.strip().splitlines()[0] if response.strip() else ""
    line = re.sub(r"^[\s#*`-]+", "", line).strip()
    line = re.sub(r"^(?:expansion|answer)\s*:\s*", "", line, flags=re.IGNORECASE)
    line = re.sub(
        rf"^{re.escape(acronym)}\s+(?:stands for|means|is)\s+",
        "",
        line,
        flags=re.IGNORECASE,
    )
    line = re.split(r"\s*[:;]\s*", line, maxsplit=1)[0].strip(" *.\"'`")
    return line


def print_scores(records):
    acronyms = [row for row in records if row["task"] == "acronym"]
    flagged = [row for row in acronyms if row["ambiguous"]]
    summaries = [row for row in records if row["task"] == "summarization"]
    for label, rows in (("ACRONYM_STRICT_MATCH", acronyms), ("FLAGGED_STRICT_MATCH", flagged)):
        if rows:
            correct = sum(row["correct"] for row in rows)
            print(f"{label}: {correct}/{len(rows)} ({100 * correct / len(rows):.2f}%)", flush=True)
        else:
            print(f"{label}: no examples", flush=True)
    if summaries:
        mean = sum(row["rouge_l_f1"] for row in summaries) / len(summaries)
        print(f"SUMMARY_ROUGE_L_F1_MEAN: {100 * mean:.2f}% over {len(summaries)} examples", flush=True)
    else:
        print("SUMMARY_ROUGE_L_F1_MEAN: no examples", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="New output file; existing files are not overwritten",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=PROJECT / "models" / "Qwen2.5-0.5B-Instruct",
        help="Local copy of the pinned base model",
    )
    parser.add_argument("--adapter-dir", type=Path, help="Local extracted LoRA adapter (optional)")
    args = parser.parse_args()
    if args.output is None:
        filename = "adapter-cpu-predictions.jsonl" if args.adapter_dir else "base-cpu-predictions-new.jsonl"
        args.output = PROJECT / "submission" / filename
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite previous predictions: {args.output}")
    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"Local model directory does not exist: {args.model_dir}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32
    ).to("cpu")
    if args.adapter_dir:
        model = load_local_adapter(model, args.adapter_dir)
    model.eval()
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    records = read_jsonl(PROJECT / "static_dataset" / "data" / "test.jsonl")
    if not records:
        raise ValueError("Held-out dataset is empty")
    elapsed = 0.0
    token_count = 0
    results = []
    with args.output.open("x", encoding="utf-8") as output_file:
        for index, row in enumerate(records, 1):
            messages = messages_for_example(row, include_answer=False)
            input_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
            )
            start = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=160 if row["task"] == "summarization" else 60,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            duration = time.perf_counter() - start
            new_tokens = generated[0][input_ids.shape[-1]:]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            item = {
                "id": row["id"],
                "task": row["task"],
                "answer": response,
                "generated_tokens": len(new_tokens),
                "elapsed_seconds": duration,
            }
            if row["task"] == "acronym":
                predicted = extract_expansion(response, row["acronym"])
                item.update(
                    acronym=row["acronym"],
                    predicted_expansion=predicted,
                    expected_expansions=row["accepted_expansions"],
                    correct=normalize(predicted) in {normalize(x) for x in row["accepted_expansions"]},
                    ambiguous=row.get("ambiguous") is True,
                )
            else:
                item.update(
                    summary_words=len(response.split()),
                    rouge_l_f1=rouge_l_f1(row["reference_summary"], response),
                )
            output_file.write(json.dumps(item, ensure_ascii=False) + "\n")
            output_file.flush()
            results.append(item)
            elapsed += duration
            token_count += len(new_tokens)
            print(f"{index}/{len(records)} {row['id']} {duration:.1f}s", flush=True)

    print(f"Expected model: {MODEL_ID}@{REVISION}; local directory: {args.model_dir}", flush=True)
    if args.adapter_dir:
        print(f"LoRA adapter: {args.adapter_dir}", flush=True)
    print(f"CPU precision=float32; CPU={platform.processor()}", flush=True)
    print(f"CPU generation: {token_count} tokens / {elapsed:.2f}s = {token_count / elapsed:.2f} tokens/s", flush=True)
    print_scores(results)
    print(f"Predictions saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
