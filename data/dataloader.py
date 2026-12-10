"""
Define the pytorch dataset for image-text pairs
"""
import os
import json
import numpy as np
import imageio.v3 as imageio
import torch
from typing import Literal
from torch.utils.data import Dataset
from transformers import CLIPProcessor

_IMAGE_EXTS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp']

class CLIPDataset(Dataset):
    def __init__(
        self,
        root,
        processor: CLIPProcessor,
        split: Literal['train', 'val', 'TEST_ORIGINAL'] = 'train',
        data_type: Literal['thermal', 'rgb', 'both', 'mixed'] = 'thermal'  # 'both' loads rgb + thermal captions; 'mixed' loads mixed_data.jsonl
    ):
        super().__init__()
        self.data_root = root
        self.split = split
        self.data_type = data_type
        self.processor = processor

        if data_type == 'both':
            # Load thermal images with BOTH rgb and thermal captions
            img_paths, captions_th = self.load_data_for_split(split, 'thermal')
            _, captions_rgb = self.load_data_for_split(split, 'rgb')
            self.img_paths = img_paths
            self.captions = captions_th          # default captions (thermal) for backwards compat
            self.captions_rgb = captions_rgb     # rgb captions for model A
            self.captions_th  = captions_th      # thermal captions for model B
        else:
            img_paths, captions = self.load_data_for_split(split, data_type)
            self.img_paths = img_paths
            self.captions = captions
            self.captions_rgb = None
            self.captions_th  = None

    def load_data_for_split(self, split, data_type):
        if data_type == 'thermal':
            jsonl_filename = 'th_data.jsonl'
        elif data_type == 'rgb':
            jsonl_filename = 'rgb_data.jsonl'
        elif data_type == 'mixed':
            jsonl_filename = 'mixed_data.jsonl'
        else:
            raise ValueError(f"Invalid data_type: {data_type}. Must be 'thermal', 'rgb', 'mixed', or 'both'")

        jsonl_path = os.path.join(self.data_root, split, jsonl_filename)
        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")

        split_dir = os.path.join(self.data_root, split)

        # Load JSONL into a stem->caption dict
        stem_to_caption = {}
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    pair = json.loads(line)
                    stem = os.path.splitext(os.path.basename(pair['file_name']))[0]
                    stem_to_caption[stem] = pair['text']
                except json.JSONDecodeError:
                    print(f"Warning: Skipping invalid JSON line: {line}")
                except KeyError as e:
                    print(f"Warning: Missing key {e} in JSON object")

        img_paths = []
        captions  = []
        no_caption = []

        for fname in sorted(os.listdir(split_dir)):
            if os.path.splitext(fname)[1].lower() not in set(_IMAGE_EXTS):
                continue
            stem = os.path.splitext(fname)[0]
            if stem in stem_to_caption:
                img_paths.append(os.path.join(split_dir, fname))
                captions.append(stem_to_caption[stem])
            else:
                no_caption.append(fname)

        if no_caption:
            print(f"Warning: {len(no_caption)} images skipped (no caption in JSONL).")

        print(f"Loaded {len(img_paths)} {data_type} samples from {split} split")
        return img_paths, captions

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        img_path = self.img_paths[index]
        image = imageio.imread(img_path).astype(np.float32)

        if image.ndim == 2:
            image = np.stack([image] * 3)
        else:
            image = image.transpose(2, 0, 1)

        if self.data_type == 'both':
            # Process image once, encode both captions separately
            caption_rgb = self.captions_rgb[index]
            caption_th  = self.captions_th[index]

            inputs_rgb = self.processor(
                text=caption_rgb, images=image,
                return_tensors='pt', padding='max_length', truncation='longest_first'
            )
            inputs_th = self.processor(
                text=caption_th, images=image,
                return_tensors='pt', padding='max_length', truncation='longest_first'
            )

            return {
                'pixel_values':       inputs_rgb['pixel_values'][0],   # same image, take once
                # RGB caption tokens -> for model A
                'input_ids_rgb':      inputs_rgb['input_ids'][0],
                'attention_mask_rgb': inputs_rgb['attention_mask'][0],
                # Thermal caption tokens -> for model B
                'input_ids_th':       inputs_th['input_ids'][0],
                'attention_mask_th':  inputs_th['attention_mask'][0],
            }
        else:
            caption = self.captions[index]
            inputs = self.processor(
                text=caption, images=image,
                return_tensors='pt', padding='max_length', truncation='longest_first'
            )
            return {k: v[0] for k, v in inputs.items()}