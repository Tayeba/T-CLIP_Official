"""
Multi-seed T-CLIP Ensemble Evaluation
======================================
Runs T-CLIP (dual-LoRA) evaluation across 3 seeds, computes:
  1. Per-seed Hit@k metrics
  2. Mean ± Std across seeds for each R@K
  3. Full report saved as {dataset}_{model}.txt

Each seed requires a pair of LoRA checkpoints:
  - Model A: Global LoRA (trained on RGB/global captions)
  - Model B: Fine-Grained LoRA (trained on thermal captions)

Usage — T-CLIP (Dual) on KAIST:
    python evaluation_tclip_multiseed.py \
        --data_root /path/to/kaist \
        --pretrained_clip_path ./clip-vit-base-patch16 \
        --lora_paths_a \
            /path/seed0/global_lora/pretrained \
            /path/seed42/global_lora/pretrained \
            /path/seed123/global_lora/pretrained \
        --lora_paths_b \
            /path/seed0/fg_lora/pretrained \
            /path/seed42/fg_lora/pretrained \
            /path/seed123/fg_lora/pretrained \
        --seeds 0 42 123 \
        --ensemble_weight 0.8 \
        --batch_size 1000 \
        --ks 1 5 10 25 50 100 \
        --retrieval_type image \
        --data_type both \
        --dataset_tag KAIST \
        --model_tag TCLIP_Dual \
        --output_dir ./results

Usage — T-CLIP (Global only, single branch through both):
    python evaluation_tclip_multiseed.py \
        --lora_paths_a /seed0/global /seed42/global /seed123/global \
        --lora_paths_b /seed0/global /seed42/global /seed123/global \
        --data_type thermal \
        --model_tag TCLIP_Global ...

Usage — T-CLIP (F-G only, single branch through both):
    python evaluation_tclip_multiseed.py \
        --lora_paths_a /seed0/fg /seed42/fg /seed123/fg \
        --lora_paths_b /seed0/fg /seed42/fg /seed123/fg \
        --data_type thermal \
        --model_tag TCLIP_FG ...
"""

import os
import json
import argparse
import numpy as np
import torch
from tqdm.auto import tqdm
from typing import Optional, Union, Literal, List
from torch.utils.data import DataLoader

from transformers import CLIPProcessor, CLIPModel
from peft import PeftConfig, PeftModel

from data.dataloader import CLIPDataset


# ─────────────────────────────────────────────────────────────────────────────
# Evaluator — identical to original evaluation_ensemble.py
# ─────────────────────────────────────────────────────────────────────────────
class Evaluator:

    def __init__(
        self,
        clip_processor:         CLIPProcessor,
        clip_model:             CLIPModel,
        backend_image_features: Optional[torch.Tensor] = None,
        backend_text_features:  Optional[torch.Tensor] = None,
        clip_model_b:           Optional[CLIPModel]    = None,
        ensemble_weight:        float                  = 0.8,
    ):
        self.processor       = clip_processor
        self.model           = clip_model
        self.device          = self.model.device
        self.dtype           = self.model.dtype
        self.backend_image_features = backend_image_features
        self.backend_text_features  = backend_text_features
        self.model_b         = clip_model_b
        self.ensemble_weight = ensemble_weight

    def _get_image_features(self, model, pixel_values):
        return model.get_image_features(
            pixel_values.to(self.device, dtype=self.dtype)
        )

    def _get_text_features(self, model, input_ids, attention_mask):
        return model.get_text_features(
            input_ids.to(self.device),
            attention_mask.to(self.device),
        )

    def extract_image_features(self, images=None, pixel_values=None):
        if images is None and pixel_values is None:
            if self.backend_image_features is None:
                raise ValueError("No image input or cached backend features.")
            return self.backend_image_features

        if images is not None:
            pixel_values = self.processor.image_processor(
                images, return_tensors='pt'
            )['pixel_values']

        feats_a = self._get_image_features(self.model, pixel_values)

        if self.model_b is not None:
            feats_b = self._get_image_features(self.model_b, pixel_values)
            feats_a = torch.nn.functional.normalize(feats_a, dim=-1)
            feats_b = torch.nn.functional.normalize(feats_b, dim=-1)
            return self.ensemble_weight * feats_a + \
                   (1.0 - self.ensemble_weight) * feats_b
        return feats_a

    def extract_text_features(
        self,
        captions=None,
        text_encoding=None,
        text_encoding_b=None,
    ):
        if captions is None and text_encoding is None:
            if self.backend_text_features is None:
                raise ValueError("No text input or cached backend features.")
            return self.backend_text_features

        if captions is not None:
            text_encoding = self.processor.tokenizer(
                captions,
                return_tensors='pt',
                padding='max_length',
                truncation='longest_first',
            )

        feats_a = self._get_text_features(
            self.model,
            text_encoding['input_ids'],
            text_encoding['attention_mask'],
        )

        if self.model_b is not None:
            enc_b   = text_encoding_b if text_encoding_b is not None \
                      else text_encoding
            feats_b = self._get_text_features(
                self.model_b,
                enc_b['input_ids'],
                enc_b['attention_mask'],
            )
            feats_a = torch.nn.functional.normalize(feats_a, dim=-1)
            feats_b = torch.nn.functional.normalize(feats_b, dim=-1)
            return self.ensemble_weight * feats_a + \
                   (1.0 - self.ensemble_weight) * feats_b
        return feats_a

    def compute_logits(self, image_features, text_features):
        logits_per_image = torch.matmul(image_features, text_features.t())
        return logits_per_image, logits_per_image.t()

    def top_k(self, logits, k, return_logits=False):
        logits_sorted, indices = torch.sort(logits, dim=-1, descending=True)
        if return_logits:
            return indices[..., :k], logits_sorted[..., :k]
        return indices[..., :k]

    def hit_ratio_k(self, logits, gt_labels, ks):
        device    = logits.device
        ks        = torch.tensor(ks).long().to(device)
        if not isinstance(gt_labels, torch.Tensor):
            gt_labels = torch.tensor(gt_labels)
        gt_labels = gt_labels.long().to(device)
        k_max     = ks.max()
        assert k_max == ks[-1], "ks must be in ascending order"

        indices_topk = self.top_k(logits, k_max)
        hit_counter  = torch.zeros_like(ks)

        for il, label in enumerate(gt_labels):
            for ik, k in enumerate(ks):
                last_k = 0 if ik == 0 else ks[ik - 1]
                if label in indices_topk[il, last_k:k]:
                    hit_counter[ik:] += 1
                    break

        return hit_counter.float() / len(gt_labels)

    def evaluate(
        self,
        gt_labels,
        ks,
        images=None,
        captions=None,
        pixel_values=None,
        text_encoding=None,
        text_encoding_b=None,
        use_backend_image_features=False,
        use_backend_text_features=False,
        for_image=True,
    ):
        if use_backend_image_features and \
                self.backend_image_features is not None:
            image_features = self.backend_image_features
        else:
            image_features = self.extract_image_features(
                images, pixel_values
            )

        if use_backend_text_features and \
                self.backend_text_features is not None:
            text_features = self.backend_text_features
        else:
            text_features = self.extract_text_features(
                captions, text_encoding, text_encoding_b
            )

        logits_per_image, logits_per_text = self.compute_logits(
            image_features, text_features
        )
        logits = logits_per_image if for_image else logits_per_text
        return self.hit_ratio_k(logits, gt_labels, ks)


# ─────────────────────────────────────────────────────────────────────────────
# Load one CLIP model (with optional LoRA)
# ─────────────────────────────────────────────────────────────────────────────
def load_clip_model(
    pretrained_clip_path: str,
    lora_path:            Optional[str],
    device:               torch.device,
    dtype:                torch.dtype,
) -> CLIPModel:
    if lora_path is not None:
        peft_config          = PeftConfig.from_pretrained(lora_path)
        pretrained_clip_path = peft_config.base_model_name_or_path

    model = CLIPModel.from_pretrained(pretrained_clip_path)

    if lora_path is not None:
        model = PeftModel.from_pretrained(
            model, lora_path, is_trainable=False
        )
    model.to(device, dtype=dtype)
    model.requires_grad_(False)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Run evaluation for one seed pair (lora_a, lora_b)
# ─────────────────────────────────────────────────────────────────────────────
def run_one_seed(
    pretrained_clip_path: str,
    lora_path_a:          str,
    lora_path_b:          str,
    eval_dset:            CLIPDataset,
    processor:            CLIPProcessor,
    batch_size:           int,
    ks:                   List[int],
    retrieval_type:       str,
    data_type:            str,
    ensemble_weight:      float,
    device:               torch.device,
    dtype:                torch.dtype,
) -> dict:
    """
    Runs full T-CLIP dual-LoRA evaluation for one seed.
    Returns {f'hit@{k}': float} for all k in ks.
    """
    model_a = load_clip_model(
        pretrained_clip_path, lora_path_a, device, dtype
    )
    model_b = load_clip_model(
        pretrained_clip_path, lora_path_b, device, dtype
    )

    evaluator = Evaluator(
        processor, model_a,
        clip_model_b=model_b,
        ensemble_weight=ensemble_weight,
    )

    use_dual = (data_type == 'both')

    # ── Build backend ─────────────────────────────────────────────────────────
    if retrieval_type == 'text':
        if use_dual:
            enc_rgb = processor.tokenizer(
                eval_dset.captions_rgb,
                return_tensors='pt',
                padding='max_length',
                truncation='longest_first',
            )
            enc_th = processor.tokenizer(
                eval_dset.captions_th,
                return_tensors='pt',
                padding='max_length',
                truncation='longest_first',
            )
            evaluator.backend_text_features = \
                evaluator.extract_text_features(
                    text_encoding=enc_rgb,
                    text_encoding_b=enc_th,
                )
        else:
            evaluator.backend_text_features = \
                evaluator.extract_text_features(
                    captions=eval_dset.captions
                )

    elif retrieval_type == 'image':
        pixel_values = []
        for i in range(len(eval_dset)):
            pixel_values.append(eval_dset[i]['pixel_values'])
        pixel_values = torch.stack(pixel_values)
        evaluator.backend_image_features = \
            evaluator.extract_image_features(pixel_values=pixel_values)

    # ── Batch evaluation ──────────────────────────────────────────────────────
    eval_dloader = DataLoader(eval_dset, batch_size=batch_size)
    indices      = torch.arange(len(eval_dset))
    hit_ratio_k_ = None

    for i, batch in enumerate(tqdm(eval_dloader,
                                   desc='  Evaluating',
                                   leave=False)):
        start     = batch_size * i
        end       = start + batch_size
        gt_labels = indices[
            start: end if end <= len(eval_dset) else len(eval_dset)
        ]
        pixel_values = batch['pixel_values']

        if 'input_ids_rgb' in batch:
            text_encoding = {
                'input_ids':      batch['input_ids_rgb'],
                'attention_mask': batch['attention_mask_rgb'],
            }
            text_encoding_b = {
                'input_ids':      batch['input_ids_th'],
                'attention_mask': batch['attention_mask_th'],
            }
        else:
            text_encoding   = {
                'input_ids':      batch['input_ids'],
                'attention_mask': batch['attention_mask'],
            }
            text_encoding_b = None

        hit_ratio_k = evaluator.evaluate(
            pixel_values=pixel_values,
            text_encoding=text_encoding,
            text_encoding_b=text_encoding_b,
            gt_labels=gt_labels,
            ks=ks,
            use_backend_text_features=(retrieval_type == 'text'),
            use_backend_image_features=(retrieval_type == 'image'),
            for_image=(retrieval_type == 'text'),
        )
        hit_ratio_k  *= len(gt_labels)
        hit_ratio_k_  = hit_ratio_k if hit_ratio_k_ is None \
                         else hit_ratio_k_ + hit_ratio_k

    hit_ratio_k = hit_ratio_k_ / len(eval_dset)
    results     = {f'hit@{k}': hit_ratio_k[i].item()
                   for i, k in enumerate(ks)}

    del model_a, model_b
    torch.cuda.empty_cache()
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Compute mean ± std across seeds
# ─────────────────────────────────────────────────────────────────────────────
def compute_mean_std(
    per_seed_results: List[dict],
    ks:               List[int],
) -> dict:
    stats = {}
    for k in ks:
        key    = f'hit@{k}'
        values = [r[key] for r in per_seed_results]
        stats[key] = {
            'mean':     float(np.mean(values)),
            'std':      float(np.std(values)),
            'per_seed': values,
        }
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# Save report
# ─────────────────────────────────────────────────────────────────────────────
def save_report(
    output_dir:       str,
    dataset_tag:      str,
    model_tag:        str,
    seeds:            List[int],
    ks:               List[int],
    retrieval_type:   str,
    data_type:        str,
    ensemble_weight:  float,
    per_seed_results: List[dict],
    stats:            dict,
):
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(
        output_dir,
        f'{dataset_tag}_{model_tag}_{data_type}_{retrieval_type}.txt'
    )
    n_seeds = len(seeds)
    lines   = []

    lines.append("=" * 70)
    lines.append(f"  Dataset         : {dataset_tag}")
    lines.append(f"  Model           : {model_tag}")
    lines.append(f"  Retrieval       : {retrieval_type}")
    lines.append(f"  Data type       : {data_type}")
    lines.append(f"  Ensemble weight : α={ensemble_weight} (A) "
                 f"/ {1-ensemble_weight:.2f} (B)")
    lines.append(f"  Seeds           : {seeds}")
    lines.append(f"  Num seeds       : {n_seeds}")
    lines.append("=" * 70)

    # ── Per-seed ──────────────────────────────────────────────────────────────
    lines.append("\n── Per-Seed Results ──────────────────────────────────────────────")
    header = f"  {'Metric':<10}" + \
             "".join([f"  Seed {s:<8}" for s in seeds])
    lines.append(header)
    lines.append("  " + "-" * (10 + 14 * n_seeds))

    for k in ks:
        key = f'hit@{k}'
        row = f"  R@{k:<8}"
        for val in stats[key]['per_seed']:
            row += f"  {val:.4f}      "
        lines.append(row)

    # ── Mean ± Std ────────────────────────────────────────────────────────────
    lines.append("\n── Mean ± Std Across Seeds ───────────────────────────────────────")
    lines.append(f"  {'Metric':<10} {'Mean':>10} {'Std':>10}")
    lines.append("  " + "-" * 32)
    for k in ks:
        key  = f'hit@{k}'
        mean = stats[key]['mean']
        std  = stats[key]['std']
        lines.append(f"  R@{k:<8} {mean:>10.4f} {std:>10.4f}")

    # ── LaTeX row ─────────────────────────────────────────────────────────────
    lines.append("\n── LaTeX Table Row (mean±std for ALL R@K) ────────────────────────")
    lines.append("")

    i2t_cells = " & ".join([
        f"{stats[f'hit@{k}']['mean']:.3f}$\\pm${stats[f'hit@{k}']['std']:.3f}"
        for k in ks
    ])
    t2i_cells = i2t_cells  # same values; replace with T2I run output

    lines.append(f"  {model_tag}")
    lines.append(f"    & {i2t_cells}")
    lines.append(f"    & {t2i_cells} \\\\")
    lines.append("")
    lines.append("  NOTE: I2T and T2I are identical here.")
    lines.append("  Run separately with --retrieval_type text/image")
    lines.append("  for independent I2T and T2I results.")
    lines.append("")
    lines.append("=" * 70)

    with open(out_path, 'w') as f:
        f.write('\n'.join(lines))

    print('\n'.join(lines))
    print(f"\n  Report saved → {out_path}")

    # JSON
    json_out = {
        'dataset':          dataset_tag,
        'model':            model_tag,
        'retrieval_type':   retrieval_type,
        'data_type':        data_type,
        'ensemble_weight':  ensemble_weight,
        'seeds':            seeds,
        'per_seed':         per_seed_results,
        'mean_std':         {
            k: {'mean': v['mean'], 'std': v['std']}
            for k, v in stats.items()
        },
    }
    json_path = out_path.replace('.txt', '.json')
    with open(json_path, 'w') as f:
        json.dump(json_out, f, indent=4)
    print(f"  JSON saved    → {json_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main(
    data_root:            str,
    pretrained_clip_path: str                       = 'openai/clip-vit-base-patch16',
    lora_paths_a:         List[str]                 = None,
    lora_paths_b:         List[str]                 = None,
    seeds:                List[int]                 = [0, 42, 123],
    ensemble_weight:      float                     = 0.8,
    batch_size:           int                       = 1000,
    ks:                   Union[int, List[int]]     = [1, 5, 10, 25, 50, 100],
    retrieval_type:       Literal['image', 'text']  = 'image',
    data_type:            Literal['thermal', 'rgb', 'both'] = 'both',
    dataset_tag:          str                       = 'KAIST',
    model_tag:            str                       = 'TCLIP_Dual',
    output_dir:           str                       = './results',
):
    assert lora_paths_a is not None, "--lora_paths_a required"
    assert lora_paths_b is not None, "--lora_paths_b required"
    assert len(lora_paths_a) == len(seeds), \
        "len(lora_paths_a) must equal len(seeds)"
    assert len(lora_paths_b) == len(seeds), \
        "len(lora_paths_b) must equal len(seeds)"

    dtype  = torch.float16
    device = torch.device('cuda:0')

    # Shared dataset + processor
    processor = CLIPProcessor.from_pretrained(pretrained_clip_path)
    eval_dset = CLIPDataset(
        root=data_root,
        split='TEST_ORIGINAL',
        processor=processor,
        data_type=data_type,
    )
    print(f"\nDataset : {dataset_tag} | Model : {model_tag}")
    print(f"Test set: {len(eval_dset)} | α={ensemble_weight} | Seeds: {seeds}\n")

    # Run per seed
    per_seed_results = []
    for idx, (seed, la, lb) in enumerate(
            zip(seeds, lora_paths_a, lora_paths_b)):
        print(f"── Seed {seed} ({idx+1}/{len(seeds)}) "
              f"──────────────────────────────")
        print(f"   LoRA A: {la}")
        print(f"   LoRA B: {lb}")

        results = run_one_seed(
            pretrained_clip_path=pretrained_clip_path,
            lora_path_a=la,
            lora_path_b=lb,
            eval_dset=eval_dset,
            processor=processor,
            batch_size=batch_size,
            ks=ks,
            retrieval_type=retrieval_type,
            data_type=data_type,
            ensemble_weight=ensemble_weight,
            device=device,
            dtype=dtype,
        )
        per_seed_results.append(results)
        print(f"   {results}")

    # Mean ± Std
    stats = compute_mean_std(per_seed_results, ks)

    print(f"\n── Mean ± Std across {len(seeds)} seeds ──────────────────────")
    for k in ks:
        key = f'hit@{k}'
        print(f"   R@{k:<6} {stats[key]['mean']:.4f} "
              f"± {stats[key]['std']:.4f}")

    # Save report
    save_report(
        output_dir=output_dir,
        dataset_tag=dataset_tag,
        model_tag=model_tag,
        seeds=seeds,
        ks=ks,
        retrieval_type=retrieval_type,
        data_type=data_type,
        ensemble_weight=ensemble_weight,
        per_seed_results=per_seed_results,
        stats=stats,
    )


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Multi-seed T-CLIP dual-LoRA evaluation'
    )
    parser.add_argument('--data_root',
                        type=str, required=True)
    parser.add_argument('--pretrained_clip_path',
                        type=str,
                        default='openai/clip-vit-base-patch16')
    parser.add_argument('--lora_paths_a',
                        type=str, nargs='+', required=True,
                        help='Global LoRA checkpoint per seed.')
    parser.add_argument('--lora_paths_b',
                        type=str, nargs='+', required=True,
                        help='Fine-Grained LoRA checkpoint per seed.')
    parser.add_argument('--seeds',
                        type=int, nargs='+', default=[0, 42, 123])
    parser.add_argument('--ensemble_weight',
                        type=float, default=0.8,
                        help='Weight for model A (Global LoRA). '
                             'Model B (F-G LoRA) gets 1-weight.')
    parser.add_argument('--batch_size',
                        type=int, default=1000)
    parser.add_argument('--ks',
                        type=int, nargs='+',
                        default=[1, 5, 10, 25, 50, 100])
    parser.add_argument('--retrieval_type',
                        type=str, default='image',
                        choices=['image', 'text'])
    parser.add_argument('--data_type',
                        type=str, default='both',
                        choices=['thermal', 'rgb', 'both'])
    parser.add_argument('--dataset_tag',
                        type=str, default='KAIST',
                        help='e.g. KAIST | FLIR | FMB')
    parser.add_argument('--model_tag',
                        type=str, default='TCLIP_Dual',
                        help='e.g. TCLIP_Dual | TCLIP_Global | TCLIP_FG')
    parser.add_argument('--output_dir',
                        type=str, default='./results')
    args = parser.parse_args()
    main(**vars(args))