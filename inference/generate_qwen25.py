#!/usr/bin/env python3
"""Greedy inference for fine-tuned Text-to-CadQuery Qwen2.5 models.

Supports single-prompt generation as well as resumable batched inference over
Hugging Face (`ricemonster/Text-to-CadQuery`) or local JSONL test sets.

Examples:
    # Single prompt
    python generate_qwen25.py \
        --model-id ricemonster/Text-to-CadQuery-Qwen2.5-7B \
        --prompt "A rectangular block with a centered cylindrical through-hole."

    # Full test set from Hugging Face (8,744 samples)
    python generate_qwen25.py \
        --model-id ricemonster/Text-to-CadQuery-Qwen2.5-7B \
        --dataset-id ricemonster/Text-to-CadQuery \
        --split test \
        --output-dir ./predictions/qwen25_7b \
        --batch-size 32

    # Local JSONL file
    python generate_qwen25.py \
        --model-id ricemonster/Text-to-CadQuery-Qwen2.5-3B \
        --input-jsonl ./data/data_test.jsonl \
        --output-dir ./predictions/qwen25_3b \
        --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

UID_RE = re.compile(r"\./stlcq/(\d{4}/\d{8})\.stl")


def format_prompt(description: str) -> str:
    return f"### Instruction:\n{description}\n\n### Response:\n"


def load_rows(args: argparse.Namespace) -> list[dict]:
    if args.input_jsonl:
        rows = []
        with args.input_jsonl.open(encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if line.strip():
                    obj = json.loads(line)
                    rows.append({"index": idx, "input": obj["input"], "output": obj.get("output", "")})
        return rows
    from datasets import load_dataset

    ds = load_dataset(args.dataset_id, split=args.split)
    return [{"index": idx, "input": row["input"], "output": row.get("output", "")} for idx, row in enumerate(ds)]


def extract_id(row: dict) -> str:
    m = UID_RE.search(row.get("output", ""))
    if m:
        return m.group(1).replace("/", "_")
    return f"{row['index']:06d}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--model-id",
        type=str,
        default="ricemonster/Text-to-CadQuery-Qwen2.5-7B",
        help="Hugging Face model ID or local checkpoint directory",
    )
    p.add_argument("--prompt", type=str, default=None, help="Single CAD description to generate code for")
    p.add_argument("--dataset-id", type=str, default="ricemonster/Text-to-CadQuery")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--input-jsonl", type=Path, default=None, help="Optional local JSONL test file")
    p.add_argument("--output-dir", type=Path, default=Path("./predictions"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--save-py", action="store_true", help="Also write each generated script to scripts/<id>.py")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    if args.prompt is not None:
        prompt = format_prompt(args.prompt)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(gen)
        return 0

    rows = load_rows(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.output_dir / "predictions.jsonl"
    scripts_dir = args.output_dir / "scripts"
    if args.save_py:
        scripts_dir.mkdir(parents=True, exist_ok=True)

    done_indices = set()
    if pred_path.exists():
        with pred_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    done_indices.add(json.loads(line)["index"])

    todo = [r for r in rows if r["index"] not in done_indices]
    print(f"Total: {len(rows):,}, already done: {len(done_indices):,}, remaining: {len(todo):,}", flush=True)

    with pred_path.open("a", encoding="utf-8") as out_fh:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            prompts = [format_prompt(r["input"]) for r in batch]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]

            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            decoded = tokenizer.batch_decode(outputs[:, prompt_len:], skip_special_tokens=True)
            for row, code in zip(batch, decoded):
                code = code.strip()
                sample_id = extract_id(row)
                rec = {"index": row["index"], "id": sample_id, "prediction": code}
                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if args.save_py:
                    (scripts_dir / f"{sample_id}.py").write_text(code + "\n", encoding="utf-8")
            out_fh.flush()
            done_now = len(done_indices) + min(start + args.batch_size, len(todo))
            print(f"Progress: {done_now:,}/{len(rows):,}", flush=True)

    print(f"Saved predictions to {pred_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
