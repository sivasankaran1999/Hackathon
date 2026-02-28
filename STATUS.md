# Project status: what’s done, what’s next, how we get to the goal

**Goal:** On-device Building Diagnostic Assistant — photo → agentic Q&A → structured diagnosis (fine-tuned Gemma 3n, no cloud).

---

## What we did so far

| Area | Done |
|------|------|
| **Planning** | PRD with phased plan (Phases 0–6), REQUIREMENTS_CHECKLIST vs hackathon, clear success criteria. |
| **Project structure** | `backend/` (FastAPI), `frontend/` (placeholder), `scripts/`, `docs/`. |
| **Environment** | `requirements.txt` (torch, transformers, FastAPI, etc.), `.env.example` (HF_TOKEN, GEMMA_MODEL). |
| **Baseline model** | `scripts/test_gemma_image.py` — load Gemma 3n locally, send image + prompt, print response. |
| **Backend stub** | `backend/app/main.py` — FastAPI app with `/health` only. |
| **Data strategy** | `docs/DATA_SOURCES.md` — verified Kaggle + Roboflow links (cracks, water, mold, plumbing, electrical), download instructions, category mapping. |
| **Docs** | README (setup, run test script), .gitignore. |

**Not done yet:** No model loader module, no `/analyze` API, no agentic loop, no fine-tuning, no training data pipeline, no frontend.

---

## What we’re going to implement now (in order)

From the PRD, the implementation order is:

| Phase | What | Why |
|-------|------|-----|
| **1** | **Vision + single-turn API** | So the app can accept an image and return the model’s text (reusable inference). |
| **2** | **Agentic loop (backend)** | Sessions, history, “question vs diagnosis” logic, structured diagnosis parsing. |
| **3** | **Fine-tuning (LoRA)** | Dataset → training data script → train adapter → load in app. |
| **4** | **Frontend (React)** | Upload/camera, chat UI, diagnosis view. |
| **5** | **Integration & demo** | Run everything locally, test with real photos, 2–3 min demo. |
| **6** | **Voice (optional)** | If time: voice in/out via Gemma 3n. |

So “what we’re going to implement now” = **Phase 1 first**, then Phase 2, then 3, 4, 5 (and 6 if time).

---

## Next step to achieve our goal (concrete)

**Immediate next:** Phase 1 — Vision + single-turn API

1. **Model loader module** — One place that loads Gemma 3n (from env), exposes e.g. `run_vision_prompt(image, prompt, max_tokens) -> str`. Reuse logic from `scripts/test_gemma_image.py`.
2. **System prompt** — Define the “building diagnostic assistant” system prompt (observations + one question or diagnosis).
3. **FastAPI endpoint** — `POST /analyze`: accept image (file upload) + optional `prompt`; return `{ "response": "..." }` using the model loader.

**Right after (or in parallel):** Data path for fine-tuning

4. **Download datasets** — Use your verified sources (Kaggle: surface crack, pipeline defect, electrical fault; Roboflow: building defect on walls, water damage finder) into e.g. `data/raw/`.
5. **`scripts/build_training_data.py`** — Read images + labels from each dataset, generate synthetic “observation + optional Q&A + diagnosis” from templates, output JSONL (or Hugging Face dataset) for LoRA.

Then: Phase 2 (agentic loop) → Phase 3 (run LoRA, load adapter) → Phase 4 (React) → Phase 5 (demo).

---

## One-line summary

**Done:** Plan, repo structure, env, test script (image → Gemma 3n), data sources doc.  
**Implementing now:** Phase 1 (model loader + `POST /analyze` + system prompt).  
**Next to reach the goal:** Phase 1 → data download + `build_training_data.py` → Phase 2 (agent loop) → Phase 3 (LoRA) → Phase 4 (React) → Phase 5 (demo).
