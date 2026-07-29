#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import base64
import io
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str((Path(__file__).parent.parent / "utils")))

from typing import Any, Dict, List, Tuple


import torch
from PIL import Image
from transformers import AutoProcessor

from direct_utils import (
    add_common_args,
    build_user_content,
    default_paths,
    load_samples,
    print_dry_run_summary,
    resolve_output_paths,
    run_direct_batch,
)

warnings.filterwarnings("ignore", message=".*torch_dtype.*deprecated.*")
warnings.filterwarnings("ignore", message=".*AutoModelForVision2Seq.*deprecated.*")
warnings.filterwarnings("ignore", message=".*fast processor.*")
warnings.filterwarnings("ignore", message=".*model of type.*")

try:
    from transformers import Qwen2_5_VLForConditionalGeneration

    MODEL_CLASS = Qwen2_5_VLForConditionalGeneration
except ImportError:
    try:
        from transformers import Qwen2VLForConditionalGeneration

        MODEL_CLASS = Qwen2VLForConditionalGeneration
    except ImportError:
        from transformers import AutoModelForVision2Seq

        MODEL_CLASS = AutoModelForVision2Seq


class DeepEyesDirectModel:
    def __init__(self, model_path: str, device: str = "cuda") -> None:
        print(f"Loading DeepEyes model from {model_path}...")
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = MODEL_CLASS.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        self.device = device
        print(f"DeepEyes model loaded successfully! (using {MODEL_CLASS.__name__})")

    def generate(
        self,
        *,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_completion_tokens: int,
    ) -> str:
        processor_messages: List[Dict[str, Any]] = []
        all_images: List[Image.Image] = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role != "user":
                continue
            if isinstance(content, str):
                processor_messages.append({"role": "user", "content": content})
                continue
            user_content: List[Dict[str, Any]] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "text":
                    text = item.get("text", "")
                    if text:
                        user_content.append({"type": "text", "text": text})
                elif item.get("type") == "image_url":
                    url = (item.get("image_url") or {}).get("url", "")
                    if url.startswith("data:image") and "," in url:
                        _, data = url.split(",", 1)
                        img = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
                        all_images.append(img)
                        user_content.append({"type": "image", "image": img})
            if user_content:
                processor_messages.append({"role": "user", "content": user_content})

        text = self.processor.apply_chat_template(
            processor_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        if all_images:
            inputs = self.processor(text=[text], images=all_images, return_tensors="pt", padding=True).to(
                self.model.device
            )
        else:
            inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_completion_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )

        return self.processor.batch_decode(
            outputs[:, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )[0]


def parse_args() -> argparse.Namespace:
    default_out_dir, default_jsonl, default_summary = default_paths("deepeyes")
    parser = argparse.ArgumentParser(description="Direct TWMI-Bench inference with local DeepEyes.")
    add_common_args(parser)
    parser.set_defaults(out_dir=str(default_out_dir), output_jsonl=str(default_jsonl), summary_json=str(default_summary))
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "download-shell/DeepEyesV2_7B_1031"),
    )
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = load_samples(args)
    out_dir, output_jsonl, summary_json = resolve_output_paths(args, "deepeyes")
    if not samples:
        print("[info] no samples selected")
        return
    if args.dry_run:
        print_dry_run_summary(samples[0], model=args.model_path, driver="deepeyes_local_direct")
        return

    model = DeepEyesDirectModel(args.model_path, args.device)

    def request_one(sample) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        user_content = build_user_content(
            sample,
            max_image_pixels=args.max_image_pixels,
            image_quality=args.image_quality,
            image_max_size_mb=args.image_max_size_mb,
        )
        raw = model.generate(
            messages=[{"role": "user", "content": user_content}],
            temperature=args.temperature,
            max_completion_tokens=args.max_completion_tokens,
        )
        return raw.strip(), {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, {"messages": "qwen_vl_direct"}

    run_direct_batch(
        samples=samples,
        args=args,
        out_dir=out_dir,
        output_jsonl=output_jsonl,
        summary_json=summary_json,
        model=args.model_path,
        driver="deepeyes_local_direct",
        request_one=request_one,
    )


if __name__ == "__main__":
    main()
