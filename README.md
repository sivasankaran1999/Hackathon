# Building Diagnostic Assistant

**Google DeepMind × InstaLILY Hackathon** — On-device AI for field technicians. Snap a photo of a building issue; Gemma 3n analyzes it and runs an agentic Q&A until it can produce a structured diagnosis and recommended actions.

## Requirements (hackathon)

- ✅ Gemma family (Gemma 3n E4B from HuggingFace)
- ✅ Fully on-device (no cloud)
- ✅ Agentic behavior (AI decides follow-up questions)
- ✅ Visual input (camera / image upload)
- 🎁 Bonus: voice input (Gemma 3n supports audio)

## Project structure

```
hackathon/
├── backend/           # FastAPI app (agentic loop, API)
│   └── app/
│       └── main.py
├── frontend/          # React UI (to be added)
├── scripts/
│   └── test_gemma_image.py   # Test: image + prompt → Gemma 3n response
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

### 1. Python environment

```bash
cd /Users/sivasankaranrajasekaran/Desktop/hackathon
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. HuggingFace token (required for Gemma 3n)

- Accept the license: [google/gemma-3n-E4B-it](https://huggingface.co/google/gemma-3n-E4B-it)
- Create a token: [HuggingFace Settings → Access Tokens](https://huggingface.co/settings/tokens)
- Copy `.env.example` to `.env` and set `HF_TOKEN=your_token`

```bash
cp .env.example .env
# Edit .env and add HF_TOKEN=...
```

### 3. Run the test script

Use any image (e.g. a photo of a crack, water stain, or electrical panel):

```bash
python scripts/test_gemma_image.py path/to/your/image.jpg
```

With a custom prompt:

```bash
python scripts/test_gemma_image.py path/to/image.jpg "What kind of damage is this and how severe?"
```

Optional: use the smaller E2B model (less VRAM) by setting in `.env`:

```env
GEMMA_MODEL=google/gemma-3n-E2B-it
```

**Hardware:** E4B runs best with ~8GB+ VRAM. On CPU it will be slow; E2B is lighter.

## Next steps

1. **Agentic loop** — After first image analysis, model decides whether to ask follow-up questions or output the final diagnosis.
2. **Structured output** — Parse model response into severity level and recommended actions.
3. **FastAPI endpoints** — `/analyze` (upload image + optional history), `/diagnosis` (return report).
4. **React frontend** — Camera/upload, chat-style Q&A, diagnosis report view.
5. **Optional:** LoRA fine-tune on building damage data; add voice input.

## License

Gemma 3n usage follows [Google Gemma terms](https://ai.google.dev/gemma/terms).
