# Fine-tune runbook (VM) — Surface Crack Detection

Use this when the VM is ready. Dataset: **Surface Crack Detection** with folders `Positive` and `Negative`.

---

## 1. On your Mac (before VM): get the dataset and repo ready

- Your dataset is at:
  - `.../archive/Positive`  (images with cracks)
  - `.../archive/Negative`  (images without cracks)
- Zip the **parent** folder (the one that contains `Positive` and `Negative`) so the VM gets:
  - `archive/Positive/...`
  - `archive/Negative/...`
- Or clone/copy the hackathon repo to the VM and upload/copy this `archive` folder into the repo (e.g. under `data/raw/surface_crack/`).

---

## 2. On the VM: one-time setup

```bash
# Clone the repo (or copy it onto the VM)
cd ~
git clone <your-repo-url> hackathon
cd hackathon

# Or if you copy the repo as a zip, unzip and cd into it
# cd hackathon

# Create venv and install deps
python3 -m venv .venv
source .venv/bin/activate   # Linux/Mac
# Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install peft

# Set your HuggingFace token (accept Gemma 3n license first at https://huggingface.co/google/gemma-3n-E2B-it)
export HF_TOKEN=your_token_here
# Or create .env in project root with: HF_TOKEN=your_token_here
```

---

## 3. Put the dataset in the right place

The training script expects a **folder-per-class** layout: one folder per label, each full of images.

**Option A — You copied `archive` into the repo**

If you have:

- `archive/Positive/...jpg`
- `archive/Negative/...jpg`

then use `archive` as the root in the next step.

**Option B — Standard layout under data/raw**

Create the layout and copy images:

```bash
mkdir -p data/raw/surface_crack
# Copy your Positive and Negative folders into data/raw/surface_crack/
cp -r /path/to/archive/Positive data/raw/surface_crack/
cp -r /path/to/archive/Negative data/raw/surface_crack/
```

So you end up with:

- `data/raw/surface_crack/Positive/*.jpg`
- `data/raw/surface_crack/Negative/*.jpg`

---

## 4. Build training JSONL

This turns images + folder names (Positive/Negative) into one JSONL file with synthetic prompt and response text.

```bash
# From repo root, with venv activated

# If dataset is at data/raw/surface_crack (Positive + Negative inside)
python scripts/build_training_data.py \
  --root data/raw/surface_crack \
  --out data/train/surface_crack.jsonl

# If dataset is at archive/ (Positive + Negative inside)
python scripts/build_training_data.py \
  --root archive \
  --out data/train/surface_crack.jsonl
```

You should see: `Wrote N examples to data/train/surface_crack.jsonl`.

---

## 5. Run LoRA fine-tuning

```bash
# From repo root, with venv activated and HF_TOKEN set

python scripts/train_lora.py \
  --data data/train/surface_crack.jsonl \
  --output_dir adapters/building-diagnostic \
  --base_model google/gemma-3n-E2B-it \
  --epochs 2 \
  --batch_size 2
```

- Training can take a while (depends on GPU and dataset size).  
- When it finishes, the adapter is in **`adapters/building-diagnostic/`** (`adapter_config.json` + `adapter_model.safetensors`).

---

## 6. Hand off the adapter

```bash
zip -r building-diagnostic-adapter.zip adapters/building-diagnostic/
```

Send **`building-diagnostic-adapter.zip`** to your teammate. They unzip it, set in `.env`:

- `GEMMA_MODEL=google/gemma-3n-E2B-it`
- `LORA_ADAPTER_PATH=/absolute/path/to/adapters/building-diagnostic`

Then start the app; it will load the fine-tuned model.

---

## Quick reference (paths for your dataset)

| Where the dataset lives on the VM | Command |
|-----------------------------------|--------|
| `data/raw/surface_crack/Positive` and `.../Negative` | `--root data/raw/surface_crack` |
| `archive/Positive` and `archive/Negative` | `--root archive` |

Same flow works for other datasets later: put each class in its own folder under a root, then run `build_training_data.py` with that root.
