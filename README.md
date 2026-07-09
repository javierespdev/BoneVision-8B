# BoneVision-8B

**BoneVision-8B** is a vision-language model for automatic bone tumor classification and structured radiological report generation from X-ray images.

Built by fine-tuning [InternVL3.5-8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B) with LoRA on the [BTXRD](https://www.nature.com/articles/s41597-024-04311-y) dataset (3,746 bone X-rays, 7 tumor classes).

**Model on HuggingFace**: [javierespdev/BoneVision-8B](https://huggingface.co/javierespdev/BoneVision-8B)

<p align="center">
  <img src="assets/demo.gif" alt="BoneVision-8B demo" width="900">
</p>

## What it does

Given a bone X-ray and basic patient context (age, sex), BoneVision-8B produces a structured radiology report:

```
Diagnosis: osteosarcoma
Findings: The imaging reveals a malignant osteosarcoma characterised by an
aggressive bone lesion with cortical destruction and soft tissue extension.
The tumor exhibits a mixed lytic and sclerotic pattern with associated
periosteal reaction and possible Codman triangle.
```

The model chooses among 7 clinically confirmed classes: osteochondroma, multiple osteochondromas, giant cell tumor, synovial osteochondroma, osteofibroma, simple bone cyst, and osteosarcoma.

## Results

Evaluated on a held-out stratified test set (n = 175).

| Model | Accuracy | F1-macro | ROUGE-L |
|-------|:--------:|:--------:|:-------:|
| InternVL3.5-8B base (zero-shot) | 35.43 % | 0.354 | — |
| **BoneVision-8B** | **74.86 %** | **0.720** | **0.705** |

Per-class F1:

| Class | Precision | Recall | F1 |
|-------|:---------:|:------:|:--:|
| Osteochondroma | 0.87 | 0.96 | 0.91 |
| Multiple osteochondromas | 0.87 | 0.96 | 0.91 |
| Osteosarcoma | 0.79 | 0.84 | 0.82 |
| Synovial osteochondroma | 0.86 | 0.67 | 0.75 |
| Giant cell tumor | 0.78 | 0.70 | 0.74 |
| Osteofibroma | 0.67 | 0.80 | 0.73 |
| Simple bone cyst | 0.50 | 0.45 | 0.47 |

## Architecture

| Component | Details |
|-----------|---------|
| Vision encoder | InternViT-300M (patch 14×14, img 448×448) |
| Language model | Qwen3-8B-Instruct |
| Fine-tuning | LoRA r=32 α=64 on all attention + FFN projections |
| Trainable params | ~83M / ~8B total (~1%) |
| Precision | bfloat16 |
| Hardware | NVIDIA A100 40GB · ~4 h |

## Repository structure

```
scripts/
├── train.py                 # LoRA fine-tuning
├── evaluate.py              # Evaluation + metrics
├── visualize_attention.py   # Vision encoder attention maps
└── setup.sh                 # Colab environment setup

notebooks/
├── 00_dataset_exploration.ipynb
├── 01_dataset_augmentation.ipynb
├── 02_class_distribution.ipynb
└── 03_test_base_internvl3_5.ipynb

data/
├── train_stratified_7cls_bal.jsonl
├── valid_stratified_7cls.jsonl
├── test_stratified_7cls.jsonl
└── images/                   # Download from BTXRD (see data/images/README.md)

experiments/
├── classification/           # Confusion matrices
└── attention/                # Attention map examples
```

## Quickstart

**Install dependencies** ([uv](https://docs.astral.sh/uv/) required):
```bash
uv sync
```

**Train:**
```bash
uv run scripts/train.py
```

**Evaluate:**
```bash
uv run scripts/evaluate.py
```

**Run the live demo on Colab** (GPU required, generates a public URL):
```bash
uv run app.py
```

## Data

Images come from the [BTXRD dataset](https://www.nature.com/articles/s41597-024-04311-y) (Yao et al., Scientific Data 2025) and are not redistributed here — see [`data/images/README.md`](data/images/README.md) for download instructions.

Radiological findings in the JSONL files were generated synthetically using GPT-4o Batch API conditioned on confirmed diagnoses and clinical metadata. No real radiologist reports are available in BTXRD.

## Citation

```bibtex
@article{wang2025internvl3_5,
  title={InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency},
  author={Wang, Weiyun and others},
  journal={arXiv preprint arXiv:2508.18265},
  year={2025}
}

@article{yao2025btxrd,
  title={A bone tumor X-ray radiograph dataset for deep learning},
  author={Yao, Liqin and others},
  journal={Scientific Data},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
