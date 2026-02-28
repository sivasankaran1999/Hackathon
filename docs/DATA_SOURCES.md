# Dataset sources for fine-tuning the Building Diagnostic Assistant

We need **images of building issues** plus **text** we can use as “conversation + diagnosis” for LoRA fine-tuning. Most public datasets give **images + class labels** (e.g. crack, leakage). We use those images and **synthesize** Q&A and diagnosis text from the labels so the model learns our format.

---

## What we need for training

- **Input:** Image (+ optional short conversation history).
- **Output:** Either (1) one follow-up question, or (2) a **structured diagnosis** (issue type, severity, summary, recommended actions).
- **Format:** Multimodal conversation (e.g. Gemma 3n chat with image + turns), ending in either a question or a diagnosis block.

So we need:
1. **Images** of building defects (crack, water damage, mold, rust, spalling, stain, etc.).
2. **Labels or captions** we can turn into:
   - “Observations” (what the model sees),
   - Optional 1–2 Q&A turns,
   - A final “diagnosis” with severity and recommended actions.

---

## Your verified dataset links (primary sources)

These are the Kaggle and Roboflow sources we’ll use for fine-tuning. Download them, then use a script to build synthetic Q&A + diagnosis from the labels.

### 1. Structural — Cracks (Kaggle)

| | |
|---|--|
| **Name** | Surface Crack Detection |
| **Size** | **40,000 images** (20k with cracks, 20k without) |
| **Link** | [kaggle.com/datasets/arunrk7/surface-crack-detection](https://www.kaggle.com/datasets/arunrk7/surface-crack-detection) |
| **Format** | Binary: crack / no crack (concrete surfaces) |
| **Use** | Primary source for **crack**; map “crack” → diagnosis (e.g. severity by size/spread); “no crack” → Normal / no defect. |

**Download:** `kaggle datasets download -d arunrk7/surface-crack-detection` (requires [Kaggle API](https://github.com/Kaggle/kaggle-api) + `kaggle.json` in `~/.kaggle/`).

---

### 2. Water damage + mold + cracks (Roboflow) — all-in-one walls

| | |
|---|--|
| **Name** | Building defect on walls |
| **Size** | **472 images** |
| **Link** | [universe.roboflow.com/builddef2/building-defect-on-walls](https://universe.roboflow.com/builddef2/building-defect-on-walls) |
| **Classes** | Crack, mold, peeling paint, water seepage |
| **Use** | Covers **crack, mold, water damage, peeling** in one dataset; object detection (bbox). Use image + class labels for synthetic diagnosis. |

**Download:** Roboflow Universe → “Download this Dataset” (format: e.g. COCO JSON or YOLO); or use [Roboflow Python API](https://docs.roboflow.com/connecting-data/roboflow-api).

---

### 3. Water damage (Roboflow) — dedicated

| | |
|---|--|
| **Name** | Water Damage Finder |
| **Size** | **182 images** |
| **Link** | [universe.roboflow.com/jonathan-lewis-8tb5o/water-damage-finder](https://universe.roboflow.com/jonathan-lewis-8tb5o/water-damage-finder) |
| **Use** | Extra **water damage** examples; object detection. License: CC BY 4.0. |

**Download:** Same as above (Roboflow download or API).

---

### 4. Plumbing — rust & pipe damage (Kaggle)

| | |
|---|--|
| **Name** | Pipeline Defect Dataset |
| **Link** | [kaggle.com/datasets/simplexitypipeline/pipeline-defect-dataset](https://www.kaggle.com/datasets/simplexitypipeline/pipeline-defect-dataset) |
| **Use** | **Rust and pipe/plumbing defects** for “plumbing” and “rust” categories in the assistant. |

**Download:** `kaggle datasets download -d simplexitypipeline/pipeline-defect-dataset`.

---

### 5. Electrical — burn marks & faults (Kaggle)

| | |
|---|--|
| **Name** | Electrical Fault detection and classification |
| **Link** | [kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification](https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification) |
| **Use** | **Electrical faults** (burn marks, faults) for the “electrical” category. |

**Download:** `kaggle datasets download -d esathyaprakash/electrical-fault-detection-and-classification`.

---

### Quick mapping to our categories

| Our category   | Datasets |
|----------------|----------|
| **Cracks**     | Surface Crack (40k), Building defect on walls (472) |
| **Water damage**| Building defect on walls (472), Water Damage Finder (182) |
| **Mold**        | Building defect on walls (472) |
| **Peeling / paint** | Building defect on walls (472) |
| **Rust / plumbing** | Pipeline Defect (Kaggle) |
| **Electrical**  | Electrical Fault (Kaggle) |
| **Normal / no defect** | Surface Crack “no crack” (20k) |

---

### How to download (recap)

- **Kaggle:** Install `kaggle` CLI, add `kaggle.json` (API key from Kaggle account). Run `kaggle datasets download -d <owner>/<dataset-slug>` in a folder (e.g. `data/raw/`).
- **Roboflow:** Sign in at [universe.roboflow.com](https://universe.roboflow.com), open the project, click “Download” and pick a format (e.g. COCO JSON); or use `roboflow` Python package and project API key.

After download, we’ll add `scripts/build_training_data.py` to: (1) walk each dataset’s images + labels, (2) generate synthetic observations + diagnosis (and optional Q&A) from templates, (3) output JSONL or Hugging Face dataset for LoRA.

---

## Other recommended sources (optional / backup)

### 1. **BD3 – Building Defects Detection Dataset** (backup: “field technician” style)

| | |
|---|--|
| **What** | 3,965 RGB images, 6 defect classes + “normal” |
| **Classes** | Algae, Major Crack, Minor Crack, Peeling, Spalling, Stain, Normal |
| **Source** | [GitHub: Praveenkottari/BD3-Dataset](https://github.com/Praveenkottari/BD3-Dataset) |
| **Why good** | Real building walls, smartphone photos ~1 m away (similar to field tech), clear class labels we can map to severity and actions |
| **Note** | Repo may contain sample images; full dataset might be linked in paper or need request. Paper: [ACM BuildSys '24](https://dl.acm.org/doi/10.1145/3671127.3698789). |

**How to use:** For each image + label (e.g. “Major Crack”), generate synthetic conversation:
- Assistant: “I see [description of defect]. [One short follow-up question if needed].”
- User: “[Short answer].”
- Assistant: “**Diagnosis:** Issue type: [defect]. Severity: [Low/Medium/High]. Summary: … Recommended actions: …”

---

### 2. **MBDD2025 / UAV building surface defects** (large, diverse)

| | |
|---|--|
| **What** | 14,471 high-resolution images, 5 defect types, 6 structure types |
| **Defect types** | Crack, leakage, corrosion, abscission, bulging |
| **Source** | [Nature Scientific Data – MBDD2025](https://www.nature.com/articles/s41597-025-06318-5). Data availability / download link is in the article (often Zenodo or similar). |
| **Why good** | Large scale, multiple defect categories, real building façades (UAV-captured) |
| **Note** | Bounding-box annotations (Pascal VOC); we use image-level class from the annotations to synthesize diagnosis text. |

**How to use:** Same as BD3: image + defect class(es) from annotations → synthetic observations + optional Q&A + diagnosis block.

---

### 3. **Concrete / crack-focused datasets** (to enrich “crack” and “damage”)

| Dataset | Content | Link / note |
|--------|---------|-------------|
| **CICS** | 12k images: no crack / simple crack / multibranched crack | [Mendeley: Cracks In Concrete Structures](https://data.mendeley.com/datasets/9brnm3c39k/1) |
| **Damage detection (concrete)** | 2,750 images, cracks + spalling + surface deterioration, bbox XML | [Mendeley: Damage Detection Dataset](https://data.mendeley.com/datasets/9t3y6hhddk/1) |
| **Structure Crack (OSUPCVLab)** | Crack images, pixel-level labels | [GitHub: OSUPCVLab/StructureCrackDataset](https://github.com/OSUPCVLab/StructureCrackDataset) |

Use for more crack/deterioration examples; map labels to our defect names and severity.

---

### 4. **ConstructionSite 10k** (Hugging Face – captions + VQA)

| | |
|---|--|
| **What** | 10,013 construction site images; **image captions** and **safety rule violation VQA** (reasoning + bbox) |
| **Source** | [Hugging Face: LouisChen15/ConstructionSite](https://huggingface.co/datasets/LouisChen15/ConstructionSite) (access may require accepting terms) |
| **Why useful** | Already has text (captions, reasoning); more “safety” than “building damage,” but we can reuse caption style or adapt for “what do you see?” + short diagnosis-like summary. |
| **Limitation** | Not defect-centric; use as optional supplement for scene understanding and language style. |

---

## Optional: disaster / damage assessment (different setting)

These are often **satellite or aerial** and disaster-focused; less like “technician photo of a wall,” but can still help with severity/damage language:

- **BRIGHT** – Multimodal (optical + SAR), building damage, disaster response.
- **DisasterM3** – Instruction-style pairs, damage assessment; [paper/dataset](https://arxiv.org/html/2505.21089v2).
- **RSCC** – Pre/post disaster, change captions with severity.

Use only if we want to add “severity” and “recommended actions” phrasing; images are not field-photo style.

---

## Practical strategy (recommended)

1. **Start with your verified sources:** Surface Crack (40k), Building defect on walls (472), Water Damage Finder (182), Pipeline Defect, Electrical Fault. Download via Kaggle API and Roboflow.
2. **Build a synthetic training set:**
   - For each (image, label):
     - Write a short “observation” (1–2 sentences) from the label.
     - Optionally add 1 turn of Q&A (e.g. “Is the affected area large?” / “Yes, about half the wall.”).
     - End with a **diagnosis block** in a fixed format, e.g.:
       - Issue type, Severity (Low/Medium/High/Critical), Summary, Recommended actions.
   - Use **templates** or a **local LLM** to vary wording so the model doesn’t just memorize one phrase per class.
3. **Export in Gemma 3n chat format:** list of messages (user: image + text; assistant: text), with the last assistant message either a question or our diagnosis block.
4. **Add a few “question-only” examples** (no diagnosis yet) so the model learns to sometimes ask a follow-up instead of diagnosing immediately.

Next step: a **script** `scripts/build_training_data.py` that: (1) loads your Kaggle + Roboflow data (or folders of images + labels), (2) generates synthetic Q&A + diagnosis from templates, (3) writes JSONL or a Hugging Face dataset ready for LoRA.

---

## Summary table

### Your verified sources (use these first)

| Source | Images | Labels | Best for |
|--------|--------|--------|----------|
| **Surface Crack (Kaggle)** | 40,000 | crack / no crack | Cracks + normal |
| **Building defect on walls (Roboflow)** | 472 | crack, mold, peeling, water seepage | Crack, mold, water, peeling |
| **Water Damage Finder (Roboflow)** | 182 | water damage | Water damage |
| **Pipeline Defect (Kaggle)** | — | plumbing/rust | Rust, pipe damage |
| **Electrical Fault (Kaggle)** | — | electrical faults | Electrical faults |

### Other / backup sources

| Source | Images | Labels / text | Best for |
|--------|--------|----------------|----------|
| **BD3** | 3,965 | 6 defect classes + normal | Field-style walls |
| **MBDD2025** | 14,471 | 5 defects, bbox | Scale, façades |
| **CICS / concrete damage** | 12k+ / 2.7k | Crack / damage type | Extra crack/deterioration |
| **ConstructionSite 10k** | 10k | Captions, VQA | Caption style (optional) |

---

## Where to get the data (links)

### Verified (Kaggle + Roboflow)

- **Surface Crack:** https://www.kaggle.com/datasets/arunrk7/surface-crack-detection  
- **Building defect on walls:** https://universe.roboflow.com/builddef2/building-defect-on-walls  
- **Water Damage Finder:** https://universe.roboflow.com/jonathan-lewis-8tb5o/water-damage-finder  
- **Pipeline Defect:** https://www.kaggle.com/datasets/simplexitypipeline/pipeline-defect-dataset  
- **Electrical Fault:** https://www.kaggle.com/datasets/esathyaprakash/electrical-fault-detection-and-classification  

### Other

- **BD3:** https://github.com/Praveenkottari/BD3-Dataset  
- **MBDD2025:** https://www.nature.com/articles/s41597-025-06318-5  
- **ConstructionSite 10k:** https://huggingface.co/datasets/LouisChen15/ConstructionSite  
- **CICS:** https://data.mendeley.com/datasets/9brnm3c39k/1  

Next step: add `scripts/build_training_data.py` to load these (starting with Kaggle + Roboflow), generate synthetic Q&A + diagnosis, and output training data for LoRA.
