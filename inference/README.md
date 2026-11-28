# Inference and Evaluation

This folder contains inference and evaluation scripts for Text-to-CadQuery models.

## Qwen2.5 Inference (`generate_qwen25.py`)

Run greedy decoding with any of the released models in our [Hugging Face Collection](https://huggingface.co/collections/ricemonster/text-to-cadquery-6b0a2cabae152d0d6f0fc823):

- [`ricemonster/Text-to-CadQuery-Qwen2.5-0.5B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-0.5B)
- [`ricemonster/Text-to-CadQuery-Qwen2.5-1.5B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-1.5B)
- [`ricemonster/Text-to-CadQuery-Qwen2.5-3B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-3B)
- [`ricemonster/Text-to-CadQuery-Qwen2.5-7B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-7B)

### Single-Prompt Generation

```bash
python inference/generate_qwen25.py \
  --model-id ricemonster/Text-to-CadQuery-Qwen2.5-7B \
  --prompt "A rectangular block with a centered cylindrical through-hole."
```

### Batch Test-Set Inference (Resumable)

Runs over the full 8,744-item test split from [`ricemonster/Text-to-CadQuery`](https://huggingface.co/datasets/ricemonster/Text-to-CadQuery) (or a local `--input-jsonl` file) and writes `predictions.jsonl` plus optional individual `.py` scripts (`--save-py`):

```bash
python inference/generate_qwen25.py \
  --model-id ricemonster/Text-to-CadQuery-Qwen2.5-7B \
  --dataset-id ricemonster/Text-to-CadQuery \
  --split test \
  --output-dir ./predictions/qwen25_7b \
  --batch-size 32 \
  --save-py
```

---

## Evaluation Utilities

- **`step3_rendering/`** — Render exported STL files into 2D views using Blender 3.2.2 (see [Objaverse-XL rendering setup](https://github.com/allenai/objaverse-xl/tree/main/scripts/rendering)).
- **`step4_gemini_eval/`** — VLM perceptual evaluation of rendered 3D models (requires your own Gemini API key).
- **`step5_compute_metrics/`** — Quantitative geometric metrics (Chamfer Distance, F1, IoU).

## Requirements

- Core inference/training: `pip install -r requirements.txt`
- Geometry execution & metrics: `cadquery`, `trimesh`, `open3d`
- Rendering (optional): Blender 3.2.2
