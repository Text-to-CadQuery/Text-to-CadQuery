#!/usr/bin/env python3
"""Full-parameter BF16 SFT for Qwen2.5-Instruct models on Text-to-CadQuery.

Matches the IEEE T-ASE controlled training protocol:
  - Models: Qwen/Qwen2.5-{0.5B,1.5B,3B,7B}-Instruct (full-parameter BF16, no LoRA/quantization)
  - Prompt format: "### Instruction:\\n{input}\\n\\n### Response:\\n{output}<eos>"
  - Loss: full-sequence causal LM loss
  - Optimizer: AdamW, lr=5e-5, 2 epochs, effective batch size=12, max_length=4096, seed=42

Examples:
    # Train directly from Hugging Face dataset (ricemonster/Text-to-CadQuery)
    python train_qwen25_sft.py --model-size 0.5B --output-dir ./runs/qwen25_0.5b
    python train_qwen25_sft.py --model-size 7B --output-dir ./runs/qwen25_7b

    # Or train from local JSONL files
    python train_qwen25_sft.py --model-size 3B \
        --train-file ./data/data_train.jsonl \
        --val-file ./data/data_val.jsonl \
        --output-dir ./runs/qwen25_3b
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

DEFAULT_MICRO_BATCH = {"0.5B": 4, "1.5B": 4, "3B": 1, "7B": 1}


def format_example(input_text: str, output_text: str, eos_token: str) -> str:
    return f"### Instruction:\n{input_text}\n\n### Response:\n{output_text}{eos_token}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model-size", choices=sorted(DEFAULT_MICRO_BATCH), default="0.5B")
    p.add_argument("--model-id", type=str, default=None, help="Override base HF model ID")
    p.add_argument("--dataset-id", type=str, default="ricemonster/Text-to-CadQuery", help="HF dataset repo ID")
    p.add_argument("--train-file", type=Path, default=None, help="Optional local data_train.jsonl")
    p.add_argument("--val-file", type=Path, default=None, help="Optional local data_val.jsonl")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--effective-batch-size", type=int, default=12)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--logging-steps", type=int, default=25)
    p.add_argument("--num-proc", type=int, default=8)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    model_id = args.model_id or f"Qwen/Qwen2.5-{args.model_size}-Instruct"
    micro_batch = args.micro_batch_size or DEFAULT_MICRO_BATCH[args.model_size]
    if args.effective_batch_size % micro_batch != 0:
        raise ValueError(
            f"effective_batch_size ({args.effective_batch_size}) must be divisible by micro_batch_size ({micro_batch})"
        )
    grad_accum = args.effective_batch_size // micro_batch

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if args.train_file and args.val_file:
        train_raw = load_dataset("json", data_files=str(args.train_file), split="train")
        val_raw = load_dataset("json", data_files=str(args.val_file), split="train")
    else:
        ds = load_dataset(args.dataset_id)
        train_raw = ds["train"]
        val_raw = ds["validation"]

    eos = tokenizer.eos_token or ""

    def tokenize(batch):
        texts = [format_example(inp, out, eos) for inp, out in zip(batch["input"], batch["output"])]
        tok = tokenizer(texts, truncation=True, max_length=args.max_length, padding=False)
        tok["labels"] = [list(ids) for ids in tok["input_ids"]]
        return tok

    train_ds = train_raw.map(tokenize, batched=True, num_proc=args.num_proc, remove_columns=train_raw.column_names)
    val_ds = val_raw.map(tokenize, batched=True, num_proc=args.num_proc, remove_columns=val_raw.column_names)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=micro_batch,
        per_device_eval_batch_size=micro_batch,
        gradient_accumulation_steps=grad_accum,
        optim="adamw_torch",
        bf16=True,
        tf32=torch.cuda.is_available(),
        gradient_checkpointing=True,
        logging_steps=args.logging_steps,
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )
    trainer.train()

    final_dir = args.output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved final checkpoint to {final_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
