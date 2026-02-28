# Handoff: Fine-tuning (teammate) ↔ App (you)

So the teammate fine-tunes on the VM and you connect the app to the fine-tuned model with no extra steps.

---

## What the teammate does (on the VM)

1. **Train**  
   - Base model: **Gemma 3n E2B-it** (`google/gemma-3n-E2B-it`) — same as the app will use.  
   - Method: **LoRA** (PEFT).  
   - Data: building-damage images + synthetic “observation / Q&A / diagnosis” (see `docs/DATA_SOURCES.md` for datasets).

2. **Save the adapter**  
   - Save to a **folder** that contains at least:
     - `adapter_config.json`
     - `adapter_model.safetensors` (or `.bin`)
   - This is the default when you use PEFT’s `model.save_pretrained(adapter_path)` (or the training script’s equivalent).

3. **Hand off**  
   - Zip that folder (or upload it somewhere) and give it to you.  
   - Tell you the **exact base model** they used (e.g. `google/gemma-3n-E2B-it`).

---

## What you do (on your machine)

1. **Unzip** the adapter into a folder, e.g. `./adapters/building-diagnostic/`.

2. **Configure the app**  
   In `.env` (or environment):
   - `GEMMA_MODEL=google/gemma-3n-E2B-it` (must match the base model they used).  
   - `LORA_ADAPTER_PATH=/absolute/path/to/adapters/building-diagnostic`  
   - For 8 GB Mac: `LOAD_IN_4BIT=1` (optional).

3. **Run the app**  
   - Start the backend as usual.  
   - The app loads **base model + adapter** and uses the fine-tuned weights for `/analyze` (and later the agentic loop). No code changes needed.

---

## Contract (so both sides stay aligned)

| Item | Teammate (VM) | You (app) |
|------|----------------|-----------|
| **Base model** | Fine-tune **Gemma 3n E2B-it** | Set `GEMMA_MODEL=google/gemma-3n-E2B-it` |
| **Adapter format** | PEFT LoRA: folder with `adapter_config.json` + `adapter_model.safetensors` | Set `LORA_ADAPTER_PATH` to that folder |
| **Delivery** | One folder (or zip of it) | Unzip → set path in `.env` |

---

## Quick test after handoff

1. Set `LORA_ADAPTER_PATH` and `GEMMA_MODEL` in `.env`.  
2. Start backend: `uvicorn backend.app.main:app --reload` (from project root).  
3. Call `POST /analyze` with an image and (optional) prompt.  
4. You should see the **fine-tuned** model’s response (e.g. building-diagnostic style and format).

No extra “connecting” step: once the adapter path is set and the app starts, it’s connected.
