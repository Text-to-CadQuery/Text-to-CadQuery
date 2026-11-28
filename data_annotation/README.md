# Data Conversion & Validation

This folder contains the deterministic `cad_vec -> CadQuery` conversion and B-rep validation scripts used to construct the **Text-to-CadQuery** dataset (**175,764** executable CadQuery programs, with no LLM involved in annotation).

- **Full Dataset on Hugging Face**: [`ricemonster/Text-to-CadQuery`](https://huggingface.co/datasets/ricemonster/Text-to-CadQuery)
- **All 175,764 CadQuery Scripts**: [`CadQuery.zip`](https://huggingface.co/datasets/ricemonster/Text-to-CadQuery/blob/main/CadQuery.zip)

![Deterministic CadQuery Translation & Validation Pipeline](./pipeline.png)

## Deterministic Conversion Pipeline (`convert_cadvec_to_cq.py`)

`convert_cadvec_to_cq.py` loads official Text2CAD `cad_vec` tensors via `CADSequence.from_vec(..., post_processing=True)`, replays the official decoder's extrusion control flow, and emits equivalent CadQuery code (`cq.Workplane("XY")` sketches, extrusions, extrinsic XYZ rotations/translations, and boolean `union`/`cut` operations).

### Usage

Requires an environment with `pythonocc-core`, `torch`, `numpy`, `scipy`, `loguru`, and a local checkout of [Text2CAD](https://github.com/SadilKhan/Text2CAD) (for `CadSeqProc/`):

```bash
python data_annotation/convert_cadvec_to_cq.py \
  --text2cad-root /path/to/Text2CAD \
  --cad-seq-zip /path/to/cad_seq.zip \
  --uids uids.txt \
  --out-root ./CQ_det \
  --log ./convert.jsonl \
  --jobs 12
```

## B-rep Geometric Validation (`validate_brep.py`)

`validate_brep.py` independently builds the official Text2CAD solid (`pythonocc`) and executes the converted CadQuery script (`cadquery` / OCP), then checks raw-coordinate B-rep validity, bounding-box extent error ($\le 2\%$), center offset ($\le 1\%$ of diagonal), volume error ($\le 5\%$), and solid count match:

```bash
# Stage 1: Official Text2CAD B-rep properties (text2cad / pythonocc environment)
python data_annotation/validate_brep.py official \
  --text2cad-root /path/to/Text2CAD \
  --cad-seq-zip /path/to/cad_seq.zip \
  --uids uids.txt \
  --out official_props.jsonl

# Stage 2: Converted CadQuery B-rep properties (cadquery environment)
python data_annotation/validate_brep.py cadquery \
  --uids uids.txt \
  --cq-root ./CQ_det \
  --out cq_props.jsonl \
  --timeout 60

# Stage 3: Compare both sets of properties
python data_annotation/validate_brep.py compare \
  --official official_props.jsonl \
  --cadquery cq_props.jsonl \
  --out validation_summary.json
```
