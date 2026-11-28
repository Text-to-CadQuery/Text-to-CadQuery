# Training

Full-parameter BF16 supervised fine-tuning (SFT) for the **Qwen2.5-Instruct** family (`0.5B`, `1.5B`, `3B`, `7B`), matching our IEEE T-ASE controlled protocol (AdamW, lr `5e-5`, 2 epochs, effective batch size `12`, max length `4096`, gradient checkpointing, full-sequence causal LM loss).

## Dataset

Automatically downloaded from Hugging Face ([`ricemonster/Text-to-CadQuery`](https://huggingface.co/datasets/ricemonster/Text-to-CadQuery)):

- `data/data_train.jsonl` — 158,276 samples
- `data/data_val.jsonl` — 8,744 samples
- `data/data_test.jsonl` — 8,744 samples

## Usage (`train_qwen25_sft.py`)

```bash
# Train directly from Hugging Face dataset
python train/train_qwen25_sft.py --model-size 0.5B --output-dir ./runs/qwen25_0.5b
python train/train_qwen25_sft.py --model-size 1.5B --output-dir ./runs/qwen25_1.5b
python train/train_qwen25_sft.py --model-size 3B   --output-dir ./runs/qwen25_3b
python train/train_qwen25_sft.py --model-size 7B   --output-dir ./runs/qwen25_7b

# Or train from local JSONL splits
python train/train_qwen25_sft.py \
  --model-size 7B \
  --train-file ./data/data_train.jsonl \
  --val-file ./data/data_val.jsonl \
  --output-dir ./runs/qwen25_7b
```

## Released Pretrained Models

All four fine-tuned checkpoints are available in our [Hugging Face Collection](https://huggingface.co/collections/ricemonster/text-to-cadquery-6b0a2cabae152d0d6f0fc823):

- [`ricemonster/Text-to-CadQuery-Qwen2.5-0.5B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-0.5B)
- [`ricemonster/Text-to-CadQuery-Qwen2.5-1.5B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-1.5B)
- [`ricemonster/Text-to-CadQuery-Qwen2.5-3B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-3B)
- [`ricemonster/Text-to-CadQuery-Qwen2.5-7B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-7B)
