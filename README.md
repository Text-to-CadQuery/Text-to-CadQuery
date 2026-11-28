# Text-to-CadQuery: Automating CAD Model Generation from Text with Scalable Large Language Models

[![IEEE T-ASE](https://img.shields.io/badge/IEEE%20T--ASE-2026-00629B.svg)](https://doi.org/10.1109/TASE.2026.3756050)
[![Hugging Face Collection](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Collection-FFD21E.svg)](https://huggingface.co/collections/ricemonster/text-to-cadquery-6b0a2cabae152d0d6f0fc823)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-175%2C764%20Scripts-blue.svg)](https://huggingface.co/datasets/ricemonster/Text-to-CadQuery)

Official repository for **Text-to-CadQuery**, accepted by **IEEE Transactions on Automation Science and Engineering (IEEE T-ASE)**.

We study direct generation of executable **CadQuery** Python programs from natural language descriptions using pretrained language models, avoiding task-specific CAD decoders. This repository provides our deterministic `cad_vec -> CadQuery` conversion and B-rep validation pipeline, full-parameter Qwen2.5 SFT training script, and inference/evaluation tools.

![Deterministic CadQuery Translation & Validation Pipeline](./data_annotation/pipeline.png)

---

## Resources on Hugging Face

All dataset artifacts and fine-tuned models are organized in one Hugging Face Collection:
👉 **[Text-to-CadQuery Hugging Face Collection](https://huggingface.co/collections/ricemonster/text-to-cadquery-6b0a2cabae152d0d6f0fc823)**

### Dataset

👉 **[`ricemonster/Text-to-CadQuery`](https://huggingface.co/datasets/ricemonster/Text-to-CadQuery)**

Deterministic `cad_vec -> CadQuery` translation of Text2CAD (no LLM in annotation), containing **175,764** executable CadQuery scripts paired with natural language descriptions:

| Split | File | Samples |
|---|---|---:|
| Train | `data/data_train.jsonl` | 158,276 |
| Validation | `data/data_val.jsonl` | 8,744 |
| Test | `data/data_test.jsonl` | 8,744 |
| **Total** | **`CadQuery.zip` / `data/`** | **175,764** |

### Pretrained Models (Qwen2.5-Instruct Family)

Full-parameter BF16 SFT models trained on deterministic CadQuery targets:

| Size | Hugging Face Model | Base Model |
|---|---|---|
| 0.5B | [`ricemonster/Text-to-CadQuery-Qwen2.5-0.5B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-0.5B) | `Qwen/Qwen2.5-0.5B-Instruct` |
| 1.5B | [`ricemonster/Text-to-CadQuery-Qwen2.5-1.5B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-1.5B) | `Qwen/Qwen2.5-1.5B-Instruct` |
| 3B | [`ricemonster/Text-to-CadQuery-Qwen2.5-3B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-3B) | `Qwen/Qwen2.5-3B-Instruct` |
| 7B | [`ricemonster/Text-to-CadQuery-Qwen2.5-7B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-7B) | `Qwen/Qwen2.5-7B-Instruct` |

---

## Quick Start

```bash
pip install -r requirements.txt
```

Generate a CadQuery program from a text description:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "ricemonster/Text-to-CadQuery-Qwen2.5-7B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)

description = "A rectangular block with a centered cylindrical through-hole."
prompt = f"### Instruction:\n{description}\n\n### Response:\n"

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=2048, do_sample=False)
code = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(code)
```

Or via CLI:

```bash
python inference/generate_qwen25.py \
  --model-id ricemonster/Text-to-CadQuery-Qwen2.5-7B \
  --prompt "A rectangular block with a centered cylindrical through-hole."
```

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── data_annotation/
│   ├── README.md
│   ├── pipeline.png               # Deterministic translation & geometric validation overview
│   ├── convert_cadvec_to_cq.py    # Official cad_vec -> CadQuery deterministic translator
│   └── validate_brep.py           # B-rep equivalence check (bbox, center, volume, solid count)
├── train/
│   ├── README.md
│   └── train_qwen25_sft.py        # Full-parameter BF16 SFT for Qwen2.5 (0.5B / 1.5B / 3B / 7B)
└── inference/
    ├── README.md
    ├── generate_qwen25.py         # Single-prompt & resumable batched greedy inference
    ├── step3_rendering/           # Blender rendering scripts
    ├── step4_gemini_eval/         # VLM perceptual evaluation
    └── step5_compute_metrics/     # Chamfer Distance, F1, IoU metrics
```

---

## Citation

If you find this work or dataset useful, please cite our IEEE T-ASE paper:

```bibtex
@ARTICLE{11810145,
  author={Xie, Haoyang and Ju, Feng},
  journal={IEEE Transactions on Automation Science and Engineering},
  title={Text-to-CadQuery: Automating CAD Model Generation from Text with Scalable Large Language Models},
  year={2026},
  volume={},
  number={},
  pages={1-1},
  keywords={Modeling;Design automation;Sequences;Sequential analysis;Training;Codes;Three-dimensional displays;Testing;Solids;Decoding;Computer-aided design (CAD);Large language models (LLMs);Generative Design;Dataset Construction and Annotation;Code-Based CAD Generation},
  doi={10.1109/TASE.2026.3756050}}
```

## Acknowledgements

We gratefully acknowledge the authors of [Text2CAD](https://github.com/SadilKhan/Text2CAD) and [DeepCAD](https://github.com/ChrisWu1997/DeepCAD) for their foundational datasets and CAD sequence representations.

## References

- **Text2CAD**: Mohammad Sadil Khan, Sankalp Sinha, Talha Uddin Sheikh, Didier Stricker, Sk Aziz Ali, Muhammad Zeshan Afzal. *Text2CAD: Generating Sequential CAD Designs from Beginner-to-Expert Level Text Prompts*.
- **DeepCAD**: Rundi Wu, Chang Xiao, Changxi Zheng. *DeepCAD: A Deep Generative Network for Computer-Aided Design Models*.
