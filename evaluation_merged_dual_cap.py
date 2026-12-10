"""
This script contains functions for CLIP evaluation
- top@k
- Optional two-model ensemble via weighted sum of features
- NEW: model A uses RGB captions, model B uses thermal captions (data_type='both')
"""

import os
import json
import argparse
import numpy as np
import torch
import imageio.v3 as imageio
from tqdm.auto import tqdm
from typing import Optional, Union, Literal
from torch.utils.data import DataLoader

from transformers import CLIPProcessor, CLIPModel
from peft import PeftConfig, PeftModel

from data.dataloader import CLIPDataset

class Evaluator:
    
    def __init__(
        self,
        clip_processor: CLIPProcessor,
        clip_model: CLIPModel,
        backend_image_features: Optional[torch.Tensor] = None,
        backend_text_features: Optional[torch.Tensor] = None,
        # ── Ensemble: second model + weight ──────────────────────────────────
        clip_model_b: Optional[CLIPModel] = None,   # second LoRA model (or None)
        ensemble_weight: float = 0.5,               # weight for model_a; (1-w) for model_b
    ):
        self.processor = clip_processor
        self.model = clip_model
        self.device = self.model.device
        self.dtype = self.model.dtype

        self.backend_image_features = backend_image_features
        self.backend_text_features = backend_text_features

        # Ensemble
        self.model_b = clip_model_b
        self.ensemble_weight = ensemble_weight      # features = w*A + (1-w)*B

    # ── Internal helper: run one model ────────────────────────────────────────
    def _get_image_features(self, model, pixel_values):
        return model.get_image_features(
            pixel_values.to(self.device, dtype=self.dtype)
        )

    def _get_text_features(self, model, input_ids, attention_mask):
        return model.get_text_features(
            input_ids.to(self.device),
            attention_mask.to(self.device),
        )

    def extract_image_features(
        self,
        images=None,
        pixel_values: Optional[torch.FloatTensor] = None,
    ):
        if images is None and pixel_values is None:
            if self.backend_image_features is None:
                raise ValueError("`backend_image_features` is None, either `images` or `pixel_values` should be given!")
            else:
                return self.backend_image_features

        if images is not None:
            if pixel_values is not None:
                print("`images` are given, ignore given `pixel_values`.")
            pixel_values = self.processor.image_processor(images, return_tensors='pt')['pixel_values']

        feats_a = self._get_image_features(self.model, pixel_values)

        if self.model_b is not None:
            feats_b = self._get_image_features(self.model_b, pixel_values)
            feats_a = torch.nn.functional.normalize(feats_a, dim=-1)
            feats_b = torch.nn.functional.normalize(feats_b, dim=-1)
            image_features = self.ensemble_weight * feats_a + (1.0 - self.ensemble_weight) * feats_b
        else:
            image_features = feats_a

        return image_features
    
    def extract_text_features(
        self,
        captions=None,
        text_encoding: Optional[dict] = None,
        # NEW: separate encodings for model A (rgb) and model B (thermal)
        text_encoding_b: Optional[dict] = None,
    ):
        if captions is None and text_encoding is None:
            if self.backend_text_features is None:
                raise ValueError("`backend_text_features` is None, either `captions` or `text_encoding` should be given!")
            else:
                return self.backend_text_features

        if captions is not None:
            if text_encoding is not None:
                print("`captions` are given, ignore given `text_encoding`.")
            text_encoding = self.processor.tokenizer(
                captions,
                return_tensors='pt',
                padding='max_length',
                truncation='longest_first',
            )

        # Model A uses text_encoding (rgb captions)
        feats_a = self._get_text_features(
            self.model,
            text_encoding['input_ids'],
            text_encoding['attention_mask'],
        )

        if self.model_b is not None:
            # NEW: Model B uses text_encoding_b (thermal captions) if provided, else same as A
            enc_b = text_encoding_b if text_encoding_b is not None else text_encoding
            feats_b = self._get_text_features(
                self.model_b,
                enc_b['input_ids'],
                enc_b['attention_mask'],
            )
            feats_a = torch.nn.functional.normalize(feats_a, dim=-1)
            feats_b = torch.nn.functional.normalize(feats_b, dim=-1)
            text_features = self.ensemble_weight * feats_a + (1.0 - self.ensemble_weight) * feats_b
        else:
            text_features = feats_a

        return text_features

        
    def compute_logits(
        self, 
        image_features: torch.Tensor,
        text_features: torch.Tensor,
    ):
        logits_per_image = torch.matmul(image_features, text_features.t())
        logits_per_text  = logits_per_image.t()
        return logits_per_image, logits_per_text
    

    def top_k(self, logits, k: int = 10, return_logits: bool = False):
        logits_sorted, indices = torch.sort(logits, dim=-1, descending=True)
        logits_topk  = logits_sorted[..., :k]
        indices_topk = indices[..., :k]
        if return_logits:
            return indices_topk, logits_topk
        return indices_topk

    def hit_ratio_k(
        self, 
        logits: torch.Tensor, 
        gt_labels: Union[list, torch.LongTensor], 
        ks: Union[list, torch.LongTensor],
    ):
        device = logits.device
        ks = torch.tensor(ks).long().to(device)
        if not isinstance(gt_labels, torch.Tensor):
            gt_labels = torch.tensor(gt_labels)
        gt_labels = gt_labels.long().to(device)

        k_max = ks.max()
        assert k_max == ks[-1], "The given ks should be in ascending order"

        indices_topk = self.top_k(logits, k_max)
        hit_counter  = torch.zeros_like(ks)

        for il, label in enumerate(gt_labels):
            for ik, k in enumerate(ks):
                last_k = 0 if ik == 0 else ks[ik-1]
                if label in indices_topk[il, last_k:k]:
                    hit_counter[ik:] += 1
                    break
        
        return hit_counter.float() / len(gt_labels)


    def evaluate(
        self, 
        gt_labels: Union[list, torch.LongTensor], 
        ks: Union[list, torch.LongTensor],
        images=None,
        captions=None,
        pixel_values: Optional[torch.FloatTensor] = None,
        text_encoding: Optional[dict] = None,
        text_encoding_b: Optional[dict] = None,   # NEW: thermal captions for model B
        use_backend_image_features: bool = False,
        use_backend_text_features: bool = False,
        replace_backend_image_features: bool = False,
        replace_backend_text_features: bool = False,
        for_image: bool = True,
    ):
        # Extract image features
        if self.backend_image_features is None and images is None and pixel_values is None:
            raise ValueError("`backend_image_features` is None, and no images or pixel values given!")
        else:
            if use_backend_image_features:
                if self.backend_image_features is None:
                    if images is not None or pixel_values is not None:
                        print("`backend_image_features` is None, using given images/pixel_values instead.")
                        image_features = self.extract_image_features(images, pixel_values)
                else:
                    image_features = self.backend_image_features
            else:
                image_features = self.extract_image_features(images, pixel_values)
        
        if replace_backend_image_features:
            self.backend_image_features = image_features
            
        # Extract text features
        if self.backend_text_features is None and captions is None and text_encoding is None:
            raise ValueError("`backend_text_features` is None, and no captions or text_encoding given!")
        else:
            if use_backend_text_features:
                if self.backend_text_features is None:
                    if captions is not None or text_encoding is not None:
                        print("`backend_text_features` is None, using given captions/text_encoding instead.")
                        text_features = self.extract_text_features(captions, text_encoding, text_encoding_b)
                else:
                    text_features = self.backend_text_features
            else:
                text_features = self.extract_text_features(captions, text_encoding, text_encoding_b)
        
        if replace_backend_text_features:
            self.backend_text_features = text_features

        logits_per_image, logits_per_text = self.compute_logits(image_features, text_features)
        logits = logits_per_image if for_image else logits_per_text

        return self.hit_ratio_k(logits, gt_labels, ks)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: load a CLIP model (optionally with LoRA)
# ─────────────────────────────────────────────────────────────────────────────
def load_clip_model(pretrained_clip_path, pretrained_lora_path, device, dtype):
    if pretrained_lora_path is not None:
        peft_config = PeftConfig.from_pretrained(pretrained_lora_path)
        pretrained_clip_path = peft_config.base_model_name_or_path

    model = CLIPModel.from_pretrained(pretrained_clip_path)

    if pretrained_lora_path is not None:
        model = PeftModel.from_pretrained(model, pretrained_lora_path, is_trainable=False)
        print(f"Loaded LoRA from: {pretrained_lora_path}")
    else:
        print(f"Loaded base CLIP from: {pretrained_clip_path}")

    model.to(device, dtype=dtype)
    model.requires_grad_(False)
    return model, pretrained_clip_path


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main(
    data_root: str = './dataset',
    pretrained_clip_path: str = None,
    pretrained_lora_path: str = None,
    # ── Ensemble args (optional) ──────────────────────────────────────────────
    pretrained_lora_path_b: Optional[str] = None,   # second LoRA model
    ensemble_weight: float = 0.5,                    # weight for model A; (1-w) for model B
    # ─────────────────────────────────────────────────────────────────────────
    batch_size: int = 1000,
    ks: Union[int, list] = 1,
    retrieval_type: Literal['image', 'text'] = 'image',
    data_type: Literal['thermal', 'rgb', 'both'] = 'thermal',
):
    dtype  = torch.float16
    device = torch.device('cuda:0')

    # ── Load model A (primary) ────────────────────────────────────────────────
    print("Loading model A ...")
    model_a, pretrained_clip_path = load_clip_model(
        pretrained_clip_path, pretrained_lora_path, device, dtype
    )
    processor = CLIPProcessor.from_pretrained(pretrained_clip_path)

    # ── Load model B (ensemble partner, optional) ─────────────────────────────
    model_b = None
    if pretrained_lora_path_b is not None:
        print("Loading model B for ensemble ...")
        model_b, _ = load_clip_model(
            pretrained_clip_path, pretrained_lora_path_b, device, dtype
        )
        print(f"Ensemble: weight_A={ensemble_weight:.2f}, weight_B={1-ensemble_weight:.2f}")

    evaluator = Evaluator(
        processor, model_a,
        clip_model_b=model_b,
        ensemble_weight=ensemble_weight,
    )
    
    # ── Dataset ───────────────────────────────────────────────────────────────
    # If model_b exists, use 'both' to load rgb+thermal captions; else use data_type as before
    effective_data_type = 'both' if (model_b is not None and data_type != 'rgb' and data_type != 'thermal') else data_type
    # Allow caller to explicitly pass data_type='both' for dual-caption mode
    eval_dset = CLIPDataset(
        root=data_root,
        split='TEST_ORIGINAL',
        processor=processor,
        data_type=data_type,   # pass as-is; use 'both' from CLI for dual-caption mode
    )

    use_dual_captions = (data_type == 'both')

    if retrieval_type == 'text':
        print("Performing text retrieval — building text backend from all captions ...")
        if use_dual_captions:
            # Build backend using rgb captions for model A, thermal for model B
            text_encoding_rgb = {
                k: v for k, v in processor.tokenizer(
                    eval_dset.captions_rgb, return_tensors='pt',
                    padding='max_length', truncation='longest_first'
                ).items()
            }
            text_encoding_th = {
                k: v for k, v in processor.tokenizer(
                    eval_dset.captions_th, return_tensors='pt',
                    padding='max_length', truncation='longest_first'
                ).items()
            }
            text_features = evaluator.extract_text_features(
                text_encoding=text_encoding_rgb,
                text_encoding_b=text_encoding_th,
            )
        else:
            text_features = evaluator.extract_text_features(eval_dset.captions)
        evaluator.backend_text_features = text_features

    elif retrieval_type == 'image':
        print("Performing image retrieval — building image backend from all images ...")
        pixel_values = []
        for i in range(len(eval_dset)):
            pixel_values.append(eval_dset[i]['pixel_values'])
        pixel_values  = torch.stack(pixel_values)
        image_features = evaluator.extract_image_features(pixel_values=pixel_values)
        evaluator.backend_image_features = image_features

    else:
        raise ValueError(f"Unsupported retrieval type: {retrieval_type}")

    eval_dloader = DataLoader(eval_dset, batch_size=batch_size)
    indices = torch.arange(len(eval_dset))
    hit_ratio_k_ = None

    for i, batch in enumerate(tqdm(eval_dloader, desc='Evaluation')):
        start = batch_size * i
        end   = start + batch_size
        gt_labels = indices[start:end] if end <= len(eval_dset) else indices[start:]

        pixel_values  = batch['pixel_values']

        if 'input_ids_rgb' in batch:   # dual-caption mode (data_type='both')
            # Model A gets RGB tokens, model B gets thermal tokens
            text_encoding = {
                'input_ids':      batch['input_ids_rgb'],
                'attention_mask': batch['attention_mask_rgb'],
            }
            text_encoding_b = {
                'input_ids':      batch['input_ids_th'],
                'attention_mask': batch['attention_mask_th'],
            }
        else:                          # single-caption mode
            text_encoding = {
                'input_ids':      batch['input_ids'],
                'attention_mask': batch['attention_mask'],
            }
            text_encoding_b = None

        hit_ratio_k = evaluator.evaluate(
            pixel_values=pixel_values,
            text_encoding=text_encoding,
            text_encoding_b=text_encoding_b,   # NEW: passed through to model B
            gt_labels=gt_labels,
            ks=ks,
            use_backend_text_features=retrieval_type == 'text',
            use_backend_image_features=retrieval_type == 'image',
            for_image=retrieval_type == 'text',
        )
        hit_ratio_k *= len(gt_labels)
        hit_ratio_k_ = hit_ratio_k if hit_ratio_k_ is None else hit_ratio_k_ + hit_ratio_k

    hit_ratio_k = hit_ratio_k_ / len(eval_dset)
    results = {f'hit@{k}': hit_ratio_k[i].item() for i, k in enumerate(ks)}
    print(results)

    # ── Save results ──────────────────────────────────────────────────────────
    json_str     = json.dumps(results, indent=4)
    results_dir  = "results"
    os.makedirs(results_dir, exist_ok=True)
    suffix   = f"_ensemble_w{ensemble_weight}" if model_b is not None else ""
    filename = f"eval_result_{data_type}_{retrieval_type}{suffix}.json"
    result_path  = os.path.join(results_dir, filename)
    with open(result_path, 'w') as f:
        f.write(json_str)
    print(f"Results saved to: {result_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CLIP evaluation')
    parser.add_argument("--data_root",             type=str,   default='./dataset')
    parser.add_argument("--pretrained_clip_path",  type=str,   default="openai/clip-vit-base-patch16")
    parser.add_argument("--pretrained_lora_path",  type=str,   default=None,
                        help="LoRA checkpoint for model A (primary).")
    parser.add_argument("--pretrained_lora_path_b",type=str,   default=None,
                        help="LoRA checkpoint for model B (ensemble partner). Omit for single-model eval.")
    parser.add_argument("--ensemble_weight",       type=float, default=0.5,
                        help="Weight for model A features. Model B gets (1 - weight). Default: 0.5.")
    parser.add_argument("--batch_size",            type=int,   default=1000)
    parser.add_argument("--ks",                    type=int,   nargs='+')
    parser.add_argument("--retrieval_type",        type=str,   default='image',
                        help="'image' or 'text'.")
    parser.add_argument("--data_type",             type=str,   default='thermal',
                        help="'thermal', 'rgb', or 'both' (dual-caption mode for ensemble).")
    args = parser.parse_args()
    main(**vars(args))