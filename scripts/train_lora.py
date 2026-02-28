#!/usr/bin/env python3
"""
LoRA fine-tune Gemma 3n E2B-it on building-diagnostic data.

Expects training JSONL from build_training_data.py:
  {"image_path": "...", "prompt": "...", "response": "..."}

Saves PEFT adapter to --output_dir (adapter_config.json + adapter_model.safetensors).
Use LORA_ADAPTER_PATH in the app to load this adapter.

Usage (on VM with GPU):
  pip install -r requirements.txt  # plus peft, transformers, torch, Pillow, datasets
  export HF_TOKEN=...
  python scripts/train_lora.py --data data/train/train.jsonl --output_dir adapters/building-diagnostic --epochs 2
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Project root for .env
_project_root = Path(__file__).resolve().parent.parent
_dotenv = _project_root / ".env"
if _dotenv.exists():
    from dotenv import load_dotenv
    load_dotenv(_dotenv)


def main():
    import argparse
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Gemma3nForConditionalGeneration, TrainingArguments, Trainer
    from peft import LoraConfig, get_peft_model, TaskType

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="Training JSONL (image_path, prompt, response)")
    ap.add_argument("--output_dir", type=Path, default=Path("adapters/building-diagnostic"))
    ap.add_argument("--base_model", type=str, default="google/gemma-3n-E2B-it")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--max_samples", type=int, default=0, help="Cap training samples (0 = all)")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("Set HF_TOKEN in .env or environment.", file=sys.stderr)
        return 1

    # Load data
    examples = []
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(json.loads(line))
            if args.max_samples and len(examples) >= args.max_samples:
                break
    if not examples:
        print("No examples in", args.data, file=sys.stderr)
        return 1
    print(f"Loaded {len(examples)} examples.")

    # Load model and processor
    print("Loading model and processor...")
    model = Gemma3nForConditionalGeneration.from_pretrained(
        args.base_model,
        token=token,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(args.base_model, token=token)
    processor.padding_side = "left"

    # LoRA
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type=TaskType.CAUSAL_LM,
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Dataset: return dict with pixel_values, input_ids, attention_mask, labels
    # Use file:// path so processor can load image; fallback to PIL if needed
    def _resolve_path(path_str):
        p = path_str if os.path.isabs(path_str) else str(_project_root / path_str)
        return p if Path(p).exists() else path_str

    class BuildingDiagnosticDataset(torch.utils.data.Dataset):
        def __init__(self, examples, processor, max_length):
            self.examples = examples
            self.processor = processor
            self.max_length = max_length

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, i):
            ex = self.examples[i]
            image_path = _resolve_path(ex["image_path"])
            prompt = ex["prompt"]
            response = ex["response"]
            img = Image.open(image_path).convert("RGB")
            # Build messages with image (path or PIL); processor may accept url= path
            url_or_img = f"file://{image_path}" if os.path.exists(image_path) else image_path
            messages_prompt = [
                {"role": "system", "content": [{"type": "text", "text": "You are a building diagnostic assistant for field technicians."}]},
                {"role": "user", "content": [{"type": "image", "url": url_or_img}, {"type": "text", "text": prompt}]},
            ]
            messages_full = messages_prompt + [{"role": "assistant", "content": response}]
            try:
                prompt_out = processor.apply_chat_template(
                    messages_prompt,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    add_generation_prompt=True,
                )
                prompt_len = prompt_out["input_ids"].shape[1]
            except Exception:
                prompt_len = 0
            try:
                full_out = processor.apply_chat_template(
                    messages_full,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    add_generation_prompt=False,
                )
                input_ids = full_out["input_ids"].squeeze(0)
                attention_mask = full_out.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.squeeze(0)
                pixel_values = full_out.get("pixel_values")
            except Exception:
                # Fallback: tokenize text only and get pixel_values from processor(images=...)
                text_full = f"{prompt}\n{response}"
                tok = processor.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_length)
                prompt_len = tok["input_ids"].shape[1]
                full_tok = processor.tokenizer(text_full, return_tensors="pt", truncation=True, max_length=self.max_length)
                input_ids = full_tok["input_ids"].squeeze(0)
                attention_mask = full_tok.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.squeeze(0)
                pv = processor.image_processor(images=[img], return_tensors="pt") if hasattr(processor, "image_processor") else None
                pixel_values = pv["pixel_values"].squeeze(0) if pv and "pixel_values" in pv else None
            labels = input_ids.clone()
            labels[: min(prompt_len, len(labels))] = -100
            if pixel_values is None:
                if hasattr(processor, "image_processor"):
                    pv = processor.image_processor(images=[img], return_tensors="pt")
                    pixel_values = pv.get("pixel_values")
                else:
                    pv = processor(images=[img], return_tensors="pt")
                    pixel_values = pv.get("pixel_values")
                if pixel_values is not None:
                    pixel_values = pixel_values.squeeze(0)
            if pixel_values is not None and pixel_values.dim() > 2:
                pixel_values = pixel_values.squeeze(0)
            return {
                "input_ids": input_ids[: self.max_length],
                "attention_mask": attention_mask[: self.max_length] if attention_mask is not None else None,
                "labels": labels[: self.max_length],
                "pixel_values": pixel_values,
            }

    train_dataset = BuildingDiagnosticDataset(examples, processor, args.max_length)

    # Collator: pad batches
    def collate_fn(batch):
        keys = batch[0].keys()
        out = {}
        for k in keys:
            vals = [b[k] for b in batch if b.get(k) is not None]
            if not vals:
                continue
            if k == "pixel_values" and vals[0].dim() == 3:
                out[k] = torch.stack(vals)
            elif k in ("input_ids", "attention_mask", "labels"):
                from torch.nn.utils.rnn import pad_sequence
                pad_id = processor.tokenizer.pad_id if hasattr(processor.tokenizer, "pad_id") else 0
                if k == "labels":
                    pad_id = -100
                out[k] = pad_sequence([v for v in vals], batch_first=True, padding_value=pad_id)
            else:
                out[k] = torch.stack(vals)
        return out

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        fp16=False,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collate_fn,
    )
    trainer.train()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print("Adapter saved to", args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
