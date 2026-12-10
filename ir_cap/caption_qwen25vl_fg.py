#!/usr/bin/env python3
"""
caption_qwen25vl_fg.py

RGB-only thermal-prediction captioning with Qwen2.5-VL / Qwen3-VL.
Reads one folder of images, generates a caption per image, appends to a jsonl:

    {"file_name": "<filename>", "text": "<caption>"}

Uses AutoModelForImageTextToText, so the same script loads Qwen2.5-VL
(model_type qwen2_5_vl) and Qwen3-VL (model_type qwen3_vl).

Setup:
    pip install torch torchvision transformers pillow accelerate

Sizing on 2x48GB:
    Qwen/Qwen2.5-VL-7B-Instruct      ~17GB bf16   single card
    Qwen/Qwen3-VL-32B-Instruct       ~64GB bf16   both cards (device_map=auto)

Usage:
    python caption_qwen25vl_fg.py \
        --rgb_dir /path/to/Visible \
        --out metadata.jsonl \
        --model Qwen/Qwen2.5-VL-7B-Instruct

Safe to re-run: completed images are skipped, failures retried.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

PROMPT = """Analyze RGB images to predict thermal infrared characteristics. For
   each image, generate exactly one caption that:

1. Begins with "Thermal infrared image"
2. Briefly describes the scene content
3. Analyzes thermal properties based on:
   - Time of day, weather conditions, and environmental factors
   - ACTIVITY-BASED HEAT SIGNATURES:
     - Moving vehicles: Hot engines, warm tires, exhaust patterns
     - Parked vehicles: Cooling engines, ambient temperature alignment
     - Pedestrians: Body heat emissions, movement-generated warmth
     - Recent activity: Warm brakes, recently parked vehicles
   - MATERIAL THERMAL PROPERTIES:
     - Metals: Rapid temperature changes (engines, exhaust)
     - Pavement: Heat retention, slow temperature changes
     - Vegetation: Evaporative cooling, typically cooler
     - Buildings: Heat leakage through windows/walls
     - Sky: Cold thermal sink affecting radiative balance
4. Uses objective, scientific language without colors or emotional terms
5. Strictly stick to caption length of 77-token CLIP models.
"""

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(folder: Path) -> list:
    return [p for p in sorted(folder.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS]


def load_done(out_path: Path) -> set:
    done, blank = set(), 0
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("file_name") and str(obj.get("text", "")).strip():
                    done.add(obj["file_name"])
                elif obj.get("file_name"):
                    blank += 1
    if blank:
        print(f"NOTE: {blank} blank record(s) on disk will be retried.")
    return done


def load_pil(path: Path, max_side: int) -> Image.Image:
    """RGB PIL image. Normalises 16-bit input so it isn't near-black."""
    img = Image.open(path)
    if img.mode in ("I;16", "I"):
        import numpy as np
        arr = np.asarray(img).astype("float32")
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / (hi - lo + 1e-6) * 255.0
        img = Image.fromarray(arr.astype("uint8"))
    if img.mode != "RGB":
        img = img.convert("RGB")
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((max(1, int(img.size[0] * scale)),
                          max(1, int(img.size[1] * scale))), Image.LANCZOS)
    return img


def main():
    ap = argparse.ArgumentParser(description="RGB-only captioning with Qwen2.5-VL / Qwen3-VL")
    ap.add_argument("--rgb_dir", required=True, help="Folder of images to caption")
    ap.add_argument("--out", default="metadata.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap on NEW images this run (applied after resume filter)")
    ap.add_argument("--max_side", type=int, default=1024,
                    help="Downscale longest edge before the processor sees it")
    ap.add_argument("--min_pixels", type=int, default=256 * 28 * 28)
    ap.add_argument("--max_pixels", type=int, default=1024 * 28 * 28,
                    help="Visual token ceiling per image. Lower this on OOM.")
    ap.add_argument("--max_new_tokens", type=int, default=200,
                    help="77-token captions need little headroom")
    ap.add_argument("--flash_attn", action="store_true",
                    help="Use flash_attention_2 (requires flash-attn installed)")
    args = ap.parse_args()

    rgb_dir = Path(args.rgb_dir)
    out_path = Path(args.out)
    if not rgb_dir.is_dir():
        print(f"ERROR: rgb_dir not found: {rgb_dir}", file=sys.stderr)
        sys.exit(1)

    images = list_images(rgb_dir)
    print(f"Images found: {len(images)}")
    if not images:
        print(f"ERROR: no images in {rgb_dir}", file=sys.stderr)
        sys.exit(1)

    done = load_done(out_path)
    todo = [p for p in images if p.name not in done]
    if args.limit:
        todo = todo[: args.limit]
    if done:
        print(f"Resuming: {len(done)} already captioned.")
    if not todo:
        print("Nothing to do.")
        return

    print(f"To process: {len(todo)} | model: {args.model}")
    print("Loading model...")

    kwargs = dict(torch_dtype=torch.bfloat16, device_map="auto")
    if args.flash_attn:
        kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs).eval()
    processor = AutoProcessor.from_pretrained(
        args.model, min_pixels=args.min_pixels, max_pixels=args.max_pixels
    )

    processed, failed = 0, []
    started = time.time()

    with open(out_path, "a", encoding="utf-8") as fout:
        for i, img_path in enumerate(todo, start=1):
            name = img_path.name
            try:
                img = load_pil(img_path, args.max_side)

                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": PROMPT},
                    ],
                }]
                chat_text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = processor(
                    text=[chat_text], images=[img], return_tensors="pt"
                ).to(model.device)

                with torch.no_grad():
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                    )
                trimmed = [out[len(inp):] for inp, out
                           in zip(inputs.input_ids, generated)]
                text = processor.batch_decode(
                    trimmed, skip_special_tokens=True,
                    clean_up_tokenization_spaces=False
                )[0].strip()
                if not text:
                    raise RuntimeError("empty response")
            except Exception as e:
                print(f"[{i}/{len(todo)}] FAILED {name}: {e}", file=sys.stderr)
                if "out of memory" in str(e).lower():
                    print("  -> lower --max_pixels (try 512*28*28) or --max_side",
                          file=sys.stderr)
                    torch.cuda.empty_cache()
                failed.append(name)
                continue

            fout.write(json.dumps({"file_name": name, "text": text},
                                  ensure_ascii=False) + "\n")
            fout.flush()
            os.fsync(fout.fileno())
            processed += 1

            elapsed = time.time() - started
            rate = processed / max(1e-6, elapsed) * 60
            eta = (len(todo) - processed) / max(1e-6, rate)
            if i % 10 == 0 or i == len(todo) or i <= 3:
                print(f"[{i}/{len(todo)}] {name} ok "
                      f"({rate:.1f}/min, ETA {eta:.0f} min, {len(failed)} failed)")

    mins = (time.time() - started) / 60
    print(f"\nDone. {processed} new entries in {out_path} ({mins:.1f} min).")
    if failed:
        print(f"{len(failed)} failed: {failed[:10]}{' ...' if len(failed) > 10 else ''}")
        print("Re-run the same command to retry only those.")


if __name__ == "__main__":
    main()