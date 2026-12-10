"""
Multi-seed evaluation script for single LoRA (and zero-shot CLIP) models.

Keeps the original Evaluator class and evaluation logic intact.
Adds:
  1. Multi-seed loop (3 seeds, 3 checkpoints per method)
  2. Mean ± std across seeds for each R@K
  3. LaTeX table output matching the paper table format
  4. Results saved as {dataset}_{method}.txt

Usage example — Global LoRA on KAIST:
    python evaluation_singlelora_multiseed.py \
        --data_root /path/to/kaist \
        --pretrained_clip_path ./clip-vit-base-patch16 \
        --lora_paths \
            /path/seed42/lora_checkpoint \
            /path/seed123/lora_checkpoint \
            /path/seed456/lora_checkpoint \
        --seeds 42 123 456 \
        --batch_size 1000 \
        --ks 1 5 10 25 50 100 \
        --retrieval_type image \
        --data_type thermal \
        --dataset_tag KAIST \
        --method_tag GlobalLoRA \
        --output_dir ./results

Usage example — Zero-shot CLIP (no LoRA, deterministic):
    python evaluation_singlelora_multiseed.py \
        --data_root /path/to/kaist \
        --pretrained_clip_path ./clip-vit-base-patch16 \
        --seeds 42 \
        --batch_size 1000 \
        --ks 1 5 10 25 50 100 \
        --retrieval_type image \
        --data_type thermal \
        --dataset_tag KAIST \
        --method_tag ZeroshotCLIP \
        --output_dir ./results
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
# Evaluator — unchanged from original evaluation.py
# ─────────────────────────────────────────────────────────────────────────────
class Evaluator:

    def __init__(
        self,
        clip_processor:         CLIPProcessor,
        clip_model:             CLIPModel,
        backend_image_features: Optional[torch.Tensor] = None,
        backend_text_features:  Optional[torch.Tensor] = None,
    ):
        self.processor = clip_processor
        self.model     = clip_model
        self.device    = self.model.device
        self.dtype     = self.model.dtype
        self.backend_image_features = backend_image_features
        self.backend_text_features  = backend_text_features

    def extract_image_features(
        self,
        images       = None,
        pixel_values: Optional[torch.FloatTensor] = None,
    ):
        if images is None and pixel_values is None:
            if self.backend_image_features is None:
                raise ValueError(
                    "`backend_image_features` is None; "
                    "provide `images` or `pixel_values`."
                )
            return self.backend_image_features

        if images is not None:
            if pixel_values is not None:
                print("`images` given — ignoring `pixel_values`.")
            pixel_values = self.processor.image_processor(
                images, return_tensors='pt'
            )
        return self.model.get_image_features(
            pixel_values.to(self.device, dtype=self.dtype)
        )

    def extract_text_features(
        self,
        captions      = None,
        text_encoding: Optional[dict] = None,
    ):
        if captions is None and text_encoding is None:
            if self.backend_text_features is None:
                raise ValueError(
                    "`backend_text_features` is None; "
                    "provide `captions` or `text_encoding`."
                )
            return self.backend_text_features

        if captions is not None:
            if text_encoding is not None:
                print("`captions` given — ignoring `text_encoding`.")
            text_encoding = self.processor.tokenizer(
                captions,
                return_tensors='pt',
                padding='max_length',
                truncation='longest_first',
            )
        return self.model.get_text_features(
            text_encoding['input_ids'].to(self.device),
            text_encoding['attention_mask'].to(self.device),
        )

    def compute_logits(self, image_features, text_features):
        logits_per_image = torch.matmul(image_features, text_features.t())
        logits_per_text  = logits_per_image.t()
        return logits_per_image, logits_per_text

    def top_k(self, logits, k: int = 10, return_logits: bool = False):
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
        images                       = None,
        captions                     = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        text_encoding: Optional[dict]             = None,
        use_backend_image_features:  bool = False,
        use_backend_text_features:   bool = False,
        replace_backend_image_features: bool = False,
        replace_backend_text_features:  bool = False,
        for_image:                   bool = True,
    ):
        # Image features
        if self.backend_image_features is None and \
                images is None and pixel_values is None:
            raise ValueError("No image input or backend features.")
        if use_backend_image_features and \
                self.backend_image_features is not None:
            image_features = self.backend_image_features
        else:
            image_features = self.extract_image_features(
                images, pixel_values
            )
        if replace_backend_image_features:
            self.backend_image_features = image_features

        # Text features
        if self.backend_text_features is None and \
                captions is None and text_encoding is None:
            raise ValueError("No text input or backend features.")
        if use_backend_text_features and \
                self.backend_text_features is not None:
            text_features = self.backend_text_features
        else:
            text_features = self.extract_text_features(
                captions, text_encoding
            )
        if replace_backend_text_features:
            self.backend_text_features = text_features

        logits_per_image, logits_per_text = self.compute_logits(
            image_features, text_features
        )
        logits = logits_per_image if for_image else logits_per_text
        return self.hit_ratio_k(logits, gt_labels, ks)


# ─────────────────────────────────────────────────────────────────────────────
# Load model for one seed
# ─────────────────────────────────────────────────────────────────────────────
def load_model(
    pretrained_clip_path: str,
    lora_path:            Optional[str],
    device:               torch.device,
    dtype:                torch.dtype,
) -> tuple:
    """
    Loads CLIP (with optional LoRA) for one seed.
    Returns (processor, model).
    """
    if lora_path is not None:
        peft_config          = PeftConfig.from_pretrained(lora_path)
        pretrained_clip_path = peft_config.base_model_name_or_path

    processor = CLIPProcessor.from_pretrained(pretrained_clip_path)
    model     = CLIPModel.from_pretrained(pretrained_clip_path)

    if lora_path is not None:
        model = PeftModel.from_pretrained(
            model, lora_path, is_trainable=False
        )

    model.to(device, dtype=dtype)
    model.requires_grad_(False)
    return processor, model


# ─────────────────────────────────────────────────────────────────────────────
# Run evaluation for one seed — identical logic to original main()
# ─────────────────────────────────────────────────────────────────────────────
def run_one_seed(
    pretrained_clip_path: str,
    lora_path:            Optional[str],
    eval_dset:            CLIPDataset,
    batch_size:           int,
    ks:                   List[int],
    retrieval_type:       str,
    device:               torch.device,
    dtype:                torch.dtype,
) -> dict:
    """
    Runs full evaluation for one seed checkpoint.
    Returns {f'hit@{k}': float} for all k in ks.
    """
    processor, model = load_model(
        pretrained_clip_path, lora_path, device, dtype
    )
    evaluator = Evaluator(processor, model)

    # Build backend features (same as original main())
    if retrieval_type == 'text':
        all_captions = eval_dset.captions
        text_features = evaluator.extract_text_features(all_captions)
        evaluator.backend_text_features = text_features

    elif retrieval_type == 'image':
        pixel_values = []
        for i in range(len(eval_dset)):
            pixel_values.append(eval_dset[i]['pixel_values'])
        pixel_values  = torch.stack(pixel_values)
        image_features = evaluator.extract_image_features(
            pixel_values=pixel_values
        )
        evaluator.backend_image_features = image_features

    # Evaluate batch by batch (same as original)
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
        pixel_values  = batch['pixel_values']
        text_encoding = {
            'input_ids':      batch['input_ids'],
            'attention_mask': batch['attention_mask'],
        }
        hit_ratio_k = evaluator.evaluate(
            pixel_values=pixel_values,
            text_encoding=text_encoding,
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

    # Free GPU memory
    del model
    torch.cuda.empty_cache()

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Compute mean ± std across seeds
# ─────────────────────────────────────────────────────────────────────────────
def compute_mean_std(
    per_seed_results: List[dict],
    ks:               List[int],
) -> dict:
    """
    Returns:
        {
          'hit@1':  {'mean': 0.067, 'std': 0.003, 'per_seed': [...]},
          'hit@5':  {...},
          ...
        }
    """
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
# Save results as .txt with LaTeX table
# ─────────────────────────────────────────────────────────────────────────────
def save_report(
    output_dir:       str,
    dataset_tag:      str,
    method_tag:       str,
    seeds:            List[int],
    ks:               List[int],
    retrieval_type:   str,
    data_type:        str,
    per_seed_results: List[dict],
    stats:            dict,
):
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(
        output_dir,
        f'{dataset_tag}_{method_tag}_{data_type}_{retrieval_type}.txt'
    )

    n_seeds = len(seeds)
    lines   = []

    # ── Header ───────────────────────────────────────────────────────────────
    lines.append("=" * 65)
    lines.append(f"  Dataset      : {dataset_tag}")
    lines.append(f"  Method       : {method_tag}")
    lines.append(f"  Retrieval    : {retrieval_type}")
    lines.append(f"  Data type    : {data_type}")
    lines.append(f"  Seeds        : {seeds}")
    lines.append(f"  Num seeds    : {n_seeds}")
    lines.append("=" * 65)

    # ── Per-seed results ─────────────────────────────────────────────────────
    lines.append("\n── Per-Seed Results ────────────────────────────────────")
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
    lines.append("\n── Mean ± Std Across Seeds ─────────────────────────────")
    lines.append(f"  {'Metric':<10} {'Mean':>10} {'Std':>10}")
    lines.append("  " + "-" * 32)
    for k in ks:
        key  = f'hit@{k}'
        mean = stats[key]['mean']
        std  = stats[key]['std']
        lines.append(f"  R@{k:<8} {mean:>10.4f} {std:>10.4f}")

    # ── LaTeX row snippet ─────────────────────────────────────────────────────
    lines.append("\n── LaTeX Table Row (mean ± std on R@1, point estimates "
                 "for R@5..R@100) ──")
    lines.append(
        "  Format: R@1 shown as mean±std; "
        "other R@K as point estimate (mean)"
    )
    lines.append("")

    def fmt_cell(k, bold=False):
        """Format one cell: R@1 gets mean±std, others get mean only."""
        key  = f'hit@{k}'
        mean = stats[key]['mean']
        std  = stats[key]['std']
        if k == 1:
            val = f"{mean:.3f}$\\pm${std:.3f}"
        else:
            val = f"{mean:.3f}"
        if bold:
            return f"\\textbf{{{val}}}"
        return val

    ks_str_i2t = " & ".join([fmt_cell(k) for k in ks])
    ks_str_t2i = " & ".join([fmt_cell(k) for k in ks])

    lines.append(f"  {method_tag}")
    lines.append(f"    & {ks_str_i2t}")
    lines.append(f"    & {ks_str_t2i} \\\\")
    lines.append("")
    lines.append("  NOTE: I2T and T2I use the same R@K values here.")
    lines.append("  Run separately with --retrieval_type image/text")
    lines.append("  to get independent I2T and T2I results.")

    # ── Full LaTeX table (paper format) ──────────────────────────────────────
    lines.append("\n── Full LaTeX Table (paper format) ─────────────────────")
    lines.append("")
    lines.append(r"\begin{table}[!htbp]")
    lines.append(
        r"  \caption{Text-Image Retrieval Recall@K on the "
        f"{dataset_tag} test set. "
        r"\textbf{Bold}: best result. "
        r"\underline{Underline}: second best. "
        r"F-G = Fine-Grained. "
        r"$\Delta$: relative R@K gain of T-CLIP (Dual) over "
        r"the strongest baseline (Global LoRA). "
        r"R@1 reported as mean\,$\pm$\,std across three "
        r"independent training runs.}"
    )
    lines.append(r"  \centering")
    lines.append(r"  \tiny")
    lines.append(r"  \setlength{\tabcolsep}{3pt}")
    lines.append(
        r"  \begin{tabular}"
        r"{l | c c c c c c | c c c c c c}"
    )
    lines.append(r"  \toprule")
    lines.append(
        r"  & \multicolumn{6}{c|}{Image-to-Text Retrieval} & "
        r"\multicolumn{6}{c}{Text-to-Image Retrieval} \\"
    )
    lines.append(
        r"  \cmidrule(lr){2-7} \cmidrule(lr){8-13}"
    )
    lines.append(
        r"  Method & R@1 & R@5 & R@10 & R@25 & R@50 & R@100 "
        r"& R@1 & R@5 & R@10 & R@25 & R@50 & R@100 \\"
    )
    lines.append(r"  \midrule")
    lines.append(r"  % ── Paste method rows here ──")
    lines.append(
        f"  % {method_tag} I2T R@1 = "
        f"{stats['hit@1']['mean']:.4f} "
        f"± {stats['hit@1']['std']:.4f}"
    )
    lines.append(r"  % ─────────────────────────────────────────────────")
    lines.append(r"  \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(f"  \\label{{tab:retrieval_{dataset_tag.lower()}}}")
    lines.append(r"\end{table}")

    # ── Write ─────────────────────────────────────────────────────────────────
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines))

    print('\n'.join(lines))
    print(f"\n  Report saved → {out_path}")

    # ── Also save JSON ────────────────────────────────────────────────────────
    json_out = {
        'dataset':        dataset_tag,
        'method':         method_tag,
        'retrieval_type': retrieval_type,
        'data_type':      data_type,
        'seeds':          seeds,
        'per_seed':       per_seed_results,
        'mean_std':       {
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
    lora_paths:           Optional[List[str]]       = None,
    seeds:                List[int]                 = [42, 123, 456],
    batch_size:           int                       = 1000,
    ks:                   Union[int, List[int]]     = [1, 5, 10, 25, 50, 100],
    retrieval_type:       Literal['image', 'text']  = 'image',
    data_type:            Literal['thermal', 'rgb', 'mixed'] = 'thermal',
    dataset_tag:          str                       = 'KAIST',
    method_tag:           str                       = 'GlobalLoRA',
    output_dir:           str                       = './results',
):
    # Validate
    if lora_paths is not None:
        assert len(lora_paths) == len(seeds), (
            f"Number of --lora_paths ({len(lora_paths)}) must match "
            f"number of --seeds ({len(seeds)})."
        )
    else:
        # Zero-shot or deterministic — run once, report same value for all seeds
        print(
            f"  No --lora_paths given. "
            f"Running single deterministic evaluation "
            f"(zero-shot or pre-trained CLIP)."
        )
        seeds     = seeds[:1]   # only need one run
        lora_paths = [None]

    dtype  = torch.float16
    device = torch.device('cuda:0')

    os.makedirs(output_dir, exist_ok=True)

    # Shared dataset (same for all seeds)
    processor_base = CLIPProcessor.from_pretrained(pretrained_clip_path)
    eval_dset      = CLIPDataset(
        root=data_root,
        split='TEST_ORIGINAL',
        processor=processor_base,
        data_type=data_type,
    )
    print(f"\nDataset : {dataset_tag} | Method : {method_tag}")
    print(f"Test set: {len(eval_dset)} samples | Seeds: {seeds}\n")

    # Run evaluation for each seed
    per_seed_results = []
    for idx, (seed, lora_path) in enumerate(zip(seeds, lora_paths)):
        print(f"── Seed {seed} ({idx+1}/{len(seeds)}) "
              f"──────────────────────────────")
        if lora_path is not None:
            print(f"   LoRA checkpoint: {lora_path}")
        else:
            print(f"   No LoRA (zero-shot / base CLIP)")

        results = run_one_seed(
            pretrained_clip_path=pretrained_clip_path,
            lora_path=lora_path,
            eval_dset=eval_dset,
            batch_size=batch_size,
            ks=ks,
            retrieval_type=retrieval_type,
            device=device,
            dtype=dtype,
        )
        per_seed_results.append(results)
        print(f"   {results}")

    # Compute mean ± std
    stats = compute_mean_std(per_seed_results, ks)

    print(f"\n── Mean ± Std across {len(seeds)} seeds ──────────────────────")
    for k in ks:
        key = f'hit@{k}'
        print(f"   R@{k:<6} {stats[key]['mean']:.4f} "
              f"± {stats[key]['std']:.4f}")

    # Save full report
    save_report(
        output_dir=output_dir,
        dataset_tag=dataset_tag,
        method_tag=method_tag,
        seeds=seeds,
        ks=ks,
        retrieval_type=retrieval_type,
        data_type=data_type,
        per_seed_results=per_seed_results,
        stats=stats,
    )


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Multi-seed evaluation for single LoRA models'
    )
    parser.add_argument(
        '--data_root', type=str, required=True
    )
    parser.add_argument(
        '--pretrained_clip_path', type=str,
        default='openai/clip-vit-base-patch16'
    )
    parser.add_argument(
        '--lora_paths', type=str, nargs='+', default=None,
        help='One LoRA checkpoint path per seed. '
             'Omit for zero-shot / base CLIP evaluation.'
    )
    parser.add_argument(
        '--seeds', type=int, nargs='+', default=[42, 123, 456]
    )
    parser.add_argument(
        '--batch_size', type=int, default=1000
    )
    parser.add_argument(
        '--ks', type=int, nargs='+',
        default=[1, 5, 10, 25, 50, 100]
    )
    parser.add_argument(
        '--retrieval_type', type=str, default='image',
        choices=['image', 'text']
    )
    parser.add_argument(
        '--data_type', type=str, default='thermal',
        choices=['thermal', 'rgb', 'mixed']
    )
    parser.add_argument(
        '--dataset_tag', type=str, default='KAIST',
        help='e.g. KAIST | FLIR | FMB'
    )
    parser.add_argument(
        '--method_tag', type=str, default='GlobalLoRA',
        help='e.g. ZeroshotCLIP | GlobalLoRA | FGLoRA | '
             'CLIPAdapter_Global | CLIPAdapter_FG'
    )
    parser.add_argument(
        '--output_dir', type=str, default='./results'
    )
    args = parser.parse_args()
    main(**vars(args))