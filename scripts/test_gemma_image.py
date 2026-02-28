#!/usr/bin/env python3
"""
Test script: Load Gemma 3n E4B locally, send an image + prompt, print the response.

Usage:
  python scripts/test_gemma_image.py path/to/image.jpg
  python scripts/test_gemma_image.py path/to/image.jpg "What damage do you see?"
  python scripts/test_gemma_image.py path/to/image.jpg  # uses default building-diagnostic prompt

Requires:
  - HF_TOKEN in .env or environment (accept Gemma 3n license at HuggingFace first)
  - ~8GB+ VRAM for E4B (or use GEMMA_MODEL=google/gemma-3n-E2B-it for less)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Load .env from project root
_project_root = Path(__file__).resolve().parent.parent
_dotenv = _project_root / ".env"
if _dotenv.exists():
    from dotenv import load_dotenv
    load_dotenv(_dotenv)

import torch
from PIL import Image


DEFAULT_PROMPT = (
    "You are a building diagnostic assistant for field technicians. "
    "Look at this image of a building issue. Describe what you see: type of damage or fault, "
    "location clues, severity indicators, and any immediate observations. Be concise."
)
MODEL_ID = os.environ.get("GEMMA_MODEL", "google/gemma-3n-E4B-it")


def get_pipeline(device: str | None = None, dtype=torch.bfloat16):
    from transformers import pipeline

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("Error: HF_TOKEN not set. Create .env from .env.example and add your HuggingFace token.", file=sys.stderr)
        print("Accept the Gemma 3n license at: https://huggingface.co/google/gemma-3n-E4B-it", file=sys.stderr)
        sys.exit(1)

    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        dtype = torch.float32  # bfloat16 not always supported on CPU

    print(f"Loading model {MODEL_ID} on {device} (dtype={dtype})...", flush=True)
    pipe = pipeline(
        task="image-text-to-text",
        model=MODEL_ID,
        device=device,
        torch_dtype=dtype,
        model_kwargs={"token": token},
    )
    print("Model loaded.", flush=True)
    return pipe


def run(image_path: str, prompt: str, max_new_tokens: int = 256) -> str:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(path).convert("RGB")
    pipe = get_pipeline()
    out = pipe(image, prompt, max_new_tokens=max_new_tokens)
    # Pipeline returns list of dicts, e.g. [{"generated_text": "..."}]
    if isinstance(out, list) and len(out) and isinstance(out[0], dict):
        return out[0].get("generated_text", str(out[0]))
    return str(out)


def main():
    parser = argparse.ArgumentParser(description="Send image + prompt to local Gemma 3n, print response.")
    parser.add_argument("image", help="Path to image file (e.g. crack, water damage, mold)")
    parser.add_argument(
        "prompt",
        nargs="?",
        default=DEFAULT_PROMPT,
        help="Text prompt (default: building diagnostic assistant prompt)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max new tokens to generate")
    args = parser.parse_args()

    try:
        response = run(args.image, args.prompt, max_new_tokens=args.max_new_tokens)
        print("\n--- Model response ---\n")
        print(response)
        print("\n--- end ---")
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
