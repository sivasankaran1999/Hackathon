# Scripts

- **test_gemma_image.py** — Load Gemma 3n locally, send an image + prompt, print the model response.
- **build_training_data.py** — Build training JSONL from raw datasets (folder-per-class or CSV). Output: one JSON object per line with `image_path`, `prompt`, `response` (synthetic from label).
- **train_lora.py** — LoRA fine-tune Gemma 3n E2B-it on that JSONL. Saves PEFT adapter to `--output_dir` for use with the app (`LORA_ADAPTER_PATH`).

## Fine-tuning flow (for VM)

1. Download datasets (see `docs/DATA_SOURCES.md`) into e.g. `data/raw/`.
2. Run **build_training_data.py** to produce `data/train/train.jsonl` (or similar).
3. Run **train_lora.py** with `--data data/train/train.jsonl --output_dir adapters/building-diagnostic`.
4. Zip the adapter folder and hand off; set `LORA_ADAPTER_PATH` in the app.
