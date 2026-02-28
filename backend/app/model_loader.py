"""
Load Gemma 3n for vision + text inference. Supports optional LoRA adapter and 4-bit quantization.

Env:
  GEMMA_MODEL     - Base model id (default: google/gemma-3n-E2B-it for edge)
  LORA_ADAPTER_PATH - Optional path to LoRA adapter folder (adapter_config.json + weights)
  LOAD_IN_4BIT    - Set to "1" or "true" for 4-bit quantization (for 8GB edge devices)
  HF_TOKEN        - HuggingFace token for gated model
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

# Lazy-loaded globals so we only load once
_loaded = False
_model = None
_processor = None
_use_pipeline = False  # True when no adapter (use pipeline in run_vision_prompt)


def _get_model_id() -> str:
    return os.environ.get("GEMMA_MODEL", "google/gemma-3n-E2B-it")


def _get_adapter_path() -> str | None:
    path = os.environ.get("LORA_ADAPTER_PATH", "").strip()
    if not path:
        return None
    p = Path(path)
    return str(p.resolve()) if p.exists() else None


def _load_in_4bit() -> bool:
    v = os.environ.get("LOAD_IN_4BIT", "").strip().lower()
    return v in ("1", "true", "yes")


def get_model_and_processor():
    """Load model (+ optional LoRA) and processor once; return (model, processor, use_pipeline). When no adapter and no 4bit, use_pipeline=True and we use pipeline in run_vision_prompt."""
    global _loaded, _model, _processor, _use_pipeline
    if _loaded:
        return _model, _processor, _use_pipeline

    import torch
    from transformers import AutoProcessor, Gemma3nForConditionalGeneration

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set. Set it in .env or environment.")

    model_id = _get_model_id()
    adapter_path = _get_adapter_path()
    use_4bit = _load_in_4bit()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    if device == "cpu" or use_4bit:
        dtype = torch.float32

    kwargs = {"token": token, "torch_dtype": dtype}
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            kwargs.pop("torch_dtype", None)
        except Exception:
            pass  # fallback to non-quantized if bitsandbytes not available

    if adapter_path or use_4bit:
        model = Gemma3nForConditionalGeneration.from_pretrained(model_id, device_map="auto", **kwargs)
        if adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
        _model = model
        _processor = AutoProcessor.from_pretrained(model_id, token=token)
        _processor.padding_side = "left"
        _use_pipeline = False
    else:
        _model = None
        _processor = None
        _use_pipeline = True
    _loaded = True
    return _model, _processor, _use_pipeline


def _run_with_pipeline(image: "Image.Image", prompt: str, max_new_tokens: int) -> str:
    from transformers import pipeline
    import torch
    token = os.environ.get("HF_TOKEN")
    model_id = _get_model_id()
    device = 0 if torch.cuda.is_available() else "cpu"
    pipe = pipeline(
        task="image-text-to-text",
        model=model_id,
        device=device,
        torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        model_kwargs={"token": token},
    )
    out = pipe(image, prompt, max_new_tokens=max_new_tokens)
    if isinstance(out, list) and out and isinstance(out[0], dict):
        return out[0].get("generated_text", str(out[0]))
    return str(out)


def run_vision_prompt(image: "Image.Image", prompt: str, max_new_tokens: int = 256) -> str:
    """Run image + text prompt through the model; return generated text. Uses LoRA adapter if LORA_ADAPTER_PATH is set."""
    _, processor, use_pipeline = get_model_and_processor()
    if use_pipeline:
        return _run_with_pipeline(image, prompt, max_new_tokens)

    model = _model
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        try:
            image.save(f.name)
            messages = [
                {"role": "system", "content": [{"type": "text", "text": "You are a building diagnostic assistant for field technicians."}]},
                {"role": "user", "content": [{"type": "image", "url": f.name}, {"type": "text", "text": prompt}]},
            ]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
            )
            inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        finally:
            try:
                os.unlink(f.name)
            except Exception:
                pass
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, cache_implementation="static", do_sample=False)
    return processor.decode(out[0], skip_special_tokens=True)
