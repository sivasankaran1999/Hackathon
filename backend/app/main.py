"""
FastAPI app for Building Diagnostic Assistant.
Agentic loop and endpoints will be added here.
"""
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse

app = FastAPI(
    title="Building Diagnostic Assistant",
    description="On-device AI for field technicians - Gemma 3n powered",
    version="0.1.0",
)

# Default prompt for single-turn analysis (Phase 1)
DEFAULT_ANALYZE_PROMPT = (
    "You are a building diagnostic assistant for field technicians. "
    "Look at this image of a building issue. Describe what you see: type of damage or fault, "
    "location clues, severity indicators, and any immediate observations. Be concise."
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    prompt: str | None = Form(default=None),
    max_new_tokens: int = Form(default=256),
):
    """Upload an image and optional text prompt; return the model's response. Uses LoRA adapter if LORA_ADAPTER_PATH is set."""
    if not image.content_type or not image.content_type.startswith("image/"):
        return JSONResponse(
            status_code=400,
            content={"detail": "Expected an image file (e.g. image/jpeg, image/png)."},
        )
    try:
        from PIL import Image
        import io
        from .model_loader import run_vision_prompt
    except ImportError as e:
        return JSONResponse(status_code=500, content={"detail": f"Import error: {e}"})

    contents = await image.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        return JSONResponse(status_code=400, content={"detail": f"Invalid image: {e}"})

    text_prompt = prompt if prompt and prompt.strip() else DEFAULT_ANALYZE_PROMPT
    try:
        response = run_vision_prompt(img, text_prompt, max_new_tokens=max_new_tokens)
        return {"response": response}
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": str(e)})
