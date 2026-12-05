"""Colab-only, small QLoRA training run using the starter bundle."""

import hashlib
import io
import json
import subprocess
import sys
import tempfile
from math import isfinite
from pathlib import Path
from zipfile import BadZipFile, ZipFile


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
BUNDLE_SHA256 = "0951abe72bad91c5fab26d6b081ec2a90819aedf4ac6bacf88312013b04586c0"
BUNDLE_NAMES = (
    "colab_trial.py", "build_dataset.py", "validate_dataset.py",
    "static_dataset_support.py", "collect_sources.py", "train.jsonl", "test.jsonl",
)


def extract_bundle(payload, destination):
    if hashlib.sha256(payload).hexdigest() != BUNDLE_SHA256:
        raise ValueError("Bundle fingerprint does not match the project bundle.")
    try:
        with ZipFile(io.BytesIO(payload)) as archive:
            for name in BUNDLE_NAMES:
                matching = [item for item in archive.infolist() if item.filename == name]
                if len(matching) != 1:
                    raise ValueError(f"Bundle member missing or duplicated: {name}")
                if matching[0].file_size > 5_000_000:
                    raise ValueError(f"Bundle member is unexpectedly large: {name}")
                (destination / name).write_bytes(archive.read(matching[0]))
    except BadZipFile as exc:
        raise ValueError("The uploaded bundle is not a valid ZIP.") from exc


def confirm_data_use():
    print(
        "IMPORTANT: The starter labels are AI-assisted and source and service "
        "terms for training remain unresolved. Read submission/data-review.md. "
        "Do not proceed unless you have checked that the material and labels "
        "may be used for this training and have reviewed their accuracy."
    )
    if input('If those checks are complete, type I CONFIRM; otherwise press Enter: ').strip() != "I CONFIRM":
        raise ValueError("Data-use and label checks were not confirmed; training was not started.")


def training_metadata(train_bytes, train_count, test_count, history, gpu_name, peak_allocated, peak_reserved):
    loss_history = []
    non_finite_metrics = []
    for index, record in enumerate(history):
        entry = dict(record)
        for metric, value in record.items():
            if not isinstance(value, float) or isfinite(value):
                continue
            if metric in {"loss", "train_loss"}:
                raise RuntimeError(f"Non-finite {metric} at step {record.get('step', 'unknown')}; no adapter was exported.")
            entry[metric] = None
            non_finite_metrics.append({"log_index": index, "metric": metric, "value": str(value)})
        loss_history.append(entry)

    return {
        "base_model": MODEL_ID,
        "base_model_revision": MODEL_REVISION,
        "train_sha256": hashlib.sha256(train_bytes).hexdigest(),
        "training_examples": train_count,
        "held_out_count_for_split_check": test_count,
        "held_out_examples_used_for_training": 0,
        "quantization": "4-bit NF4 with LoRA adapter",
        "training_compute_dtype": "float32",
        "epochs": 1,
        "seed": 42,
        "gpu_name": gpu_name,
        "peak_pytorch_allocated_gib": peak_allocated,
        "peak_pytorch_reserved_gib": peak_reserved,
        "loss_history": loss_history,
        "non_finite_metrics": non_finite_metrics,
        "limitations": "Adapter only. Memory numbers are not total GPU memory. No safety or held-out evaluation was run.",
    }


def validate_adapter_weights(model):
    import torch

    trainable = [(name, weight) for name, weight in model.named_parameters() if weight.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable adapter weights found; no adapter was exported.")
    for name, weight in trainable:
        if not torch.isfinite(weight.detach()).all().item():
            raise RuntimeError(f"Non-finite adapter weight: {name}; no adapter was exported.")


def main():
    from google.colab import files
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU detected. Select a T4 GPU in Runtime > Change runtime type.")
    output = Path.cwd() / "defence_training_result.zip"
    if output.exists():
        raise FileExistsError(f"Output already exists; move it before rerunning: {output}")

    confirm_data_use()
    print("Upload defence_colab_bundle.zip from the project folder.")
    uploads = files.upload()
    if len(uploads) != 1:
        raise ValueError("Upload exactly one defence_colab_bundle.zip.")
    payload = next(iter(uploads.values()))

    with tempfile.TemporaryDirectory(prefix="defence_training_") as temporary:
        work = Path(temporary)
        extract_bundle(payload, work)
        module_names = ("colab_trial", "build_dataset", "validate_dataset", "static_dataset_support", "collect_sources")
        if any(name in sys.modules for name in module_names):
            raise RuntimeError("Start a fresh Colab runtime before running this cell.")
        sys.path.insert(0, str(work))
        from colab_trial import audit_splits, encode_training_example, read_jsonl_bytes

        train_bytes = (work / "train.jsonl").read_bytes()
        train = read_jsonl_bytes(train_bytes, "train.jsonl")
        held_out = read_jsonl_bytes((work / "test.jsonl").read_bytes(), "test.jsonl")
        train_count, test_count = audit_splits(train, held_out)
        print(f"Split check passed: {train_count} training and {test_count} held-out examples.")
        print("Installing dependencies and downloading the public base model; internet is required.")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "transformers==4.51.3",
            "peft==0.15.2", "accelerate>=1.6,<2", "bitsandbytes>=0.45.5,<0.51",
        ])

        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
            DataCollatorForSeq2Seq, Trainer, TrainingArguments,
        )

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        tokenizer.padding_side = "right"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float32,
        )
        torch.cuda.reset_peak_memory_stats()
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, quantization_config=quantization,
            device_map={"": 0}, torch_dtype=torch.float32,
        )
        encoded_train = [encode_training_example(row, tokenizer) for row in train]
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none", task_type="CAUSAL_LM",
        ))
        model.print_trainable_parameters()
        args = TrainingArguments(
            output_dir=str(work / "training"), num_train_epochs=1,
            per_device_train_batch_size=1, gradient_accumulation_steps=4,
            learning_rate=0.0002, logging_steps=1, save_strategy="no",
            fp16=False, logging_nan_inf_filter=False, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, report_to=[],
            label_names=["labels"], remove_unused_columns=False, seed=42,
        )
        trainer = Trainer(
            model=model, args=args, train_dataset=encoded_train,
            data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
        )
        trainer.train()
        metadata = training_metadata(
            train_bytes, train_count, test_count, trainer.state.log_history,
            torch.cuda.get_device_name(0),
            round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            round(torch.cuda.max_memory_reserved() / 1024**3, 3),
        )
        validate_adapter_weights(model)
        if metadata["non_finite_metrics"]:
            metrics = ", ".join(sorted({entry["metric"] for entry in metadata["non_finite_metrics"]}))
            print(f"WARNING: Non-finite training diagnostics ({metrics}) recorded as null; see training_info.json.")

        model.config.use_cache = True
        adapter = work / "adapter"
        adapter.mkdir()
        model.save_pretrained(adapter, safe_serialization=True)
        tokenizer.save_pretrained(adapter)
        (adapter / "training_info.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
        with ZipFile(output, "x") as archive:
            for path in sorted(adapter.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(adapter))
        print(f"Training finished. Adapter and loss history saved to: {output}")
        print("This is an adapter only; the base model is needed separately. No test or safety score was produced.")
        files.download(str(output))


if __name__ == "__main__":
    main()
