
# T-CLIP: Enabling Thermal Perception for Contrastive Language-Image Pretraining

**Tayeba Qazi, Ayush Maheshwari, Prerana Mukherjee, Brejesh Lall**

*Transactions on Machine Learning Research (TMLR), 2026*

[Paper](https://openreview.net/forum?id=vlzqdDvDcu) · [Project page](https://tayeba.github.io/T-CLIP-project/) · [arXiv](https://arxiv.org/abs/2606.00673) · [Video](https://youtu.be/NwMGD_dLOY8)

---


## Overview

T-CLIP adapts CLIP to thermal imagery using two independently trained LoRA branches: global scene descriptions and fine-grained thermal descriptions. IR-Cap generates complementary captions from visible images. At inference, normalized branch features are combined with a configurable weight alpha for cross-modal retrieval.

For methodology figures, qualitative results, and additional details, please visit our [project page](https://tayeba.github.io/T-CLIP-project/).


## Installation

Use Python 3.10 or newer and a CUDA-compatible PyTorch installation.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
accelerate config
```

Use a separate environment for the newer Qwen captioning API:

```bash
python -m venv .venv-caption
source .venv-caption/bin/activate
pip install -r requirements-captioning.txt
```

## IR-Cap Caption Generation

```bash
python ir_cap/caption_qwen25vl_rgb.py \
    --rgb_dir ./visible/train \
    --out rgb_data.jsonl \
    --model Qwen/Qwen2.5-VL-72B-Instruct

python ir_cap/caption_qwen25vl_fg.py \
    --rgb_dir ./visible/train \
    --out th_data.jsonl \
    --model Qwen/Qwen2.5-VL-72B-Instruct
```

## Dataset Preparation

Obtain KAIST, FLIR ADAS and FMB from their original websites and organize each benchmark separately:

```text
dataset/KAIST/
├── train/          # thermal images + rgb_data.jsonl + th_data.jsonl
├── val/            # same layout
└── TEST_ORIGINAL/  # same layout
```

Example JSONL record:

```json
{"file_name":"example.png","text":"A pedestrian stands beside a vehicle on a street."}
```

The `rgb_data.jsonl` mode means global captions paired with thermal images, not RGB image training. `th_data.jsonl` means fine-grained captions; `mixed` reads `mixed_data.jsonl` when available.

## Train Independent LoRA Branches

```bash
accelerate launch train.py --config configs/global_example.yaml
accelerate launch train.py --config configs/finegrained_example.yaml
```

Adapters are saved under `output/<exp_name>/pretrained`.

## Retrieval Evaluation

Run from the repository root. `--retrieval_type image` retrieves images from text (T2I); `text` retrieves text from images (I2T). Use both directions for reporting. `--ks` specifies recall cutoffs.

### Zero-shot CLIP

```bash
python evaluation.py \
    --data_root dataset/KAIST \
    --data_type thermal \
    --retrieval_type image \
    --ks 1 5 10 \
    --batch_size 64
```

### Single Global Adapter

```bash
python evaluation.py \
    --data_root dataset/KAIST \
    --pretrained_lora_path output/kaist_global/pretrained \
    --data_type rgb \
    --retrieval_type image \
    --ks 1 5 10 \
    --batch_size 64
```

### Dual-caption T-CLIP

```bash
python evaluation_merged_dual_cap.py \
    --data_root dataset/KAIST \
    --pretrained_lora_path output/kaist_global/pretrained \
    --pretrained_lora_path_b output/kaist_finegrained/pretrained \
    --ensemble_weight 0.8 \
    --data_type both \
    --retrieval_type image \
    --ks 1 5 10 \
    --batch_size 64
```

Use `--data_type rgb` or `thermal` or both with that script.

## Multi-seed Evaluation

Train independent adapters for each seed and supply paths in the same order as the seed list. Example paths below are placeholders for actual trained checkpoints.

```bash
python evaluation_tclip_multiseed.py \
    --data_root dataset/KAIST \
    --lora_paths_a \
        output/global_seed0/pretrained \
        output/global_seed42/pretrained \
        output/global_seed123/pretrained \
    --lora_paths_b \
        output/fg_seed0/pretrained \
        output/fg_seed42/pretrained \
        output/fg_seed123/pretrained \
    --seeds 0 42 123 \
    --ensemble_weight 0.8 \
    --data_type both \
    --retrieval_type image \
    --ks 1 5 10 25 50 100 \
    --dataset_tag KAIST \
    --model_tag TCLIP_Dual \
    --batch_size 64
```

```bash
python evaluation_singlelora_multiseed.py \
    --data_root dataset/KAIST \
    --lora_paths \
        output/global_seed0/pretrained \
        output/global_seed42/pretrained \
        output/global_seed123/pretrained \
    --seeds 0 42 123 \
    --data_type rgb \
    --retrieval_type image \
    --ks 1 5 10 25 50 100 \
    --dataset_tag KAIST \
    --method_tag GlobalLoRA \
    --batch_size 64
```

## Acknowledgements

Our implementation builds upon the [CLIP-Finetune](https://github.com/lizhiqi49/CLIP-Finetune) repository. We thank the original author for making the code publicly available.

## Citation

```bibtex
@article{qazi2026tclip,
    title={T-CLIP: Enabling Thermal Perception for Contrastive Language-Image Pretraining},
    author={Qazi, Tayeba and Maheshwari, Ayush and Mukherjee, Prerana and Lall, Brejesh},
    journal={Transactions on Machine Learning Research},
    year={2026},
    url={https://openreview.net/forum?id=vlzqdDvDcu}
}
```
