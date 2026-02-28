# Product Requirements Document: Building Diagnostic Assistant

**Hackathon:** Google DeepMind × InstaLILY On-Device AI Hackathon  
**Document version:** 1.0  
**Last updated:** Feb 28, 2025

---

## 1. Product overview

### 1.1 Vision

An **on-device AI building diagnostic assistant** for field technicians. The technician takes a photo of a building issue (crack, water damage, rust, mold, electrical fault, etc.). A **fine-tuned Gemma 3n** model analyzes the image and **autonomously** decides what follow-up questions to ask. It keeps asking until it has enough information, then produces a **structured diagnosis** (severity level + recommended actions). Everything runs **fully on-device**—no cloud, no internet required.

### 1.2 Why on-device

- Technicians work in **basements, tunnels, remote sites** with no signal.
- **Client building data is confidential** and must not leave the device.
- **Real-time, low-latency** feedback is required for field use.

### 1.3 Target user

**Field technicians** (facilities, property management, contractors) who inspect buildings and need quick, consistent help identifying issues and next steps—without sending photos to the cloud.

---

## 2. Problem statement

- Inspections are **inconsistent** and depend on individual experience.
- **Documentation** of severity and recommended actions is often ad hoc.
- Technicians in **low-connectivity** areas can’t rely on cloud tools.
- **Sensitive** building and client data cannot be sent to external APIs.

---

## 3. Hackathon requirements (must satisfy)

| # | Requirement | How we satisfy it |
|---|-------------|-------------------|
| 1 | **Fine-tuned on-device Gemma** | LoRA fine-tune Gemma 3n E4B-it (or E2B-it) on building-damage / diagnostic data. |
| 2 | **Agentic behavior** | Model autonomously decides: “ask one more question” vs “output final diagnosis,” and acts accordingly. |
| 3 | **Visual input** | Camera or image upload of the building issue; image is primary input to the agent. |
| 4 | **Genuine on-device reason** | Confidentiality, offline use, latency—documented and reflected in design. |
| 5 | **Voice (optional bonus)** | Gemma 3n native audio; add voice input/output if time allows. |

---

## 4. Solution summary

1. **Image in** → Technician uploads or captures a photo of the issue.
2. **First analysis** → On-device Gemma 3n (fine-tuned) describes what it sees (damage type, location clues, severity hints).
3. **Agentic loop** → Model decides: *Do I have enough to diagnose?*
   - **No** → Model outputs **one targeted follow-up question**; technician answers; repeat with image + conversation history.
   - **Yes** → Model outputs **final diagnosis** (structured).
4. **Structured output** → Diagnosis includes: issue type, severity (e.g. Low / Medium / High / Critical), summary, recommended actions.
5. **All on-device** → Model runs locally (Hugging Face Transformers); no data leaves the device.

---

## 5. User flow (end-to-end)

```
[Technician]                    [System]
     |                               |
     |  1. Upload / capture photo    |
     | ---------------------------->|
     |                               |  2. Run vision + initial analysis
     |                               |     (fine-tuned Gemma 3n)
     |  3. Show observations +       |
     |     first question (or        |
     |     diagnosis if enough)      |
     | <----------------------------|
     |                               |
     |  4. Technician answers        |
     | ---------------------------->|
     |                               |  5. Agent decides: question or diagnose?
     |  6a. Next question            |
     |  OR 6b. Final diagnosis       |
     | <----------------------------|
     |                               |
     |  (repeat 4–6 until 6b)       |
     |                               |
     |  7. Display structured        |
     |     diagnosis + actions       |
     | <----------------------------|
```

---

## 6. Technical architecture

### 6.1 Stack

| Layer | Choice | Notes |
|-------|--------|--------|
| **Model** | Gemma 3n E4B-it (or E2B-it) | Multimodal (image + text); optional audio. |
| **Fine-tuning** | LoRA via Hugging Face / Unsloth | Building-damage / diagnostic examples. |
| **Inference** | Hugging Face Transformers (on-device) | Same process as backend; no separate server. |
| **Backend** | Python, FastAPI | Agent loop, session state, structured parsing. |
| **Frontend** | React | Upload/camera, chat-style Q&A, diagnosis view. |

### 6.2 High-level components

- **Vision pipeline** – Load image, run through Gemma 3n (with optional history), return text (observations / question / diagnosis).
- **Agent loop** – Maintain conversation state; call model; parse response to detect “question” vs “diagnosis”; if diagnosis, parse into structured fields.
- **Structured output** – Either prompt engineering + regex/JSON parsing, or (later) fine-tuned function/structured output. For hackathon: simple, robust parsing from model text.
- **API** – FastAPI: e.g. `POST /session` (start), `POST /session/{id}/message` (image + text), response = next question or diagnosis.

### 6.3 Data flow

- Image + conversation history → **single multimodal prompt** → Gemma 3n → raw text.
- Backend interprets raw text: “question” vs “diagnosis” (e.g. by delimiter or keyword), then if diagnosis, extract severity and actions (e.g. regex or simple JSON block in prompt).

---

## 7. Step-by-step implementation plan

Implementation is ordered so each step builds on the previous. Do them in sequence unless you explicitly choose to skip or shorten one (e.g. defer fine-tuning and use base model for demo).

---

### Phase 0: Environment and baseline (already done)

| Step | What to do | Done? |
|------|------------|--------|
| 0.1 | Project structure (backend, frontend, scripts) | ✅ |
| 0.2 | Python venv + requirements (torch, transformers, FastAPI, etc.) | ✅ |
| 0.3 | Test script: load Gemma 3n, send image + prompt, print response | ✅ |
| 0.4 | README, .env.example, REQUIREMENTS_CHECKLIST, PRD | ✅ |

---

### Phase 1: Vision + single-turn API

**Goal:** Backend can accept an image and a text prompt and return the model’s text response. No agent loop yet.

| Step | What to do | Output / acceptance |
|------|------------|----------------------|
| 1.1 | **Model loader module** – Single place that loads Gemma 3n (from env: model id, device). Expose a function: `run_vision_prompt(image, prompt, max_tokens) -> str`. | Reusable inference function used by API and scripts. |
| 1.2 | **FastAPI endpoint** – e.g. `POST /analyze`: body = image (file upload) + optional `prompt` (string). Return `{ "response": "..." }`. | Curl/Postman: upload image, get model text back. |
| 1.3 | **System prompt** – Define a fixed system prompt for “building diagnostic assistant” (observations + one question, or diagnosis if enough). Use it in 1.1 when building the full user message. | Consistent behavior for next phase. |

---

### Phase 2: Agentic loop (backend)

**Goal:** Multi-turn conversation. Backend keeps session state; model receives image + full history; we decide from the response whether it’s a “question” or “diagnosis.”

| Step | What to do | Output / acceptance |
|------|------------|----------------------|
| 2.1 | **Session state** – In-memory store: `session_id -> { image (first), messages: [{role, content}] }`. Endpoints: `POST /session` (create, optionally with initial image), `POST /session/{id}/message` (append user message; optionally replace image). | Can create session and send multiple messages. |
| 2.2 | **Prompt construction** – Build multimodal prompt: system prompt + first image + conversation history (user/assistant). For each turn, include the initial image only once (or per turn if model API requires); append new user message. | Model sees full context. |
| 2.3 | **Agent decision logic** – After model response, classify it as either **next_question** or **diagnosis**. Simple rule: e.g. if response contains a delimiter like `---DIAGNOSIS---` or a structured block (e.g. `## Diagnosis`), treat as diagnosis; else treat as question. | Backend can branch: return question to user vs. parse and return diagnosis. |
| 2.4 | **Structured diagnosis** – Define format (e.g. severity, summary, recommended_actions). In system prompt, ask model to output diagnosis in that format (e.g. markdown or JSON block). Parse from response (regex or simple JSON extract). Return `{ "type": "question", "content": "..." }` or `{ "type": "diagnosis", "severity": "...", "summary": "...", "actions": [...] }`. | API returns either next question or structured diagnosis. |
| 2.5 | **“Enough info” behavior** – In system prompt, instruct model: “After the first image, either ask one short follow-up question OR, if you have enough to diagnose, output the diagnosis block.” For subsequent turns: “Given the new answer, either ask one more question OR output the diagnosis block.” | Agent autonomously chooses question vs. diagnose each turn. |

---

### Phase 3: Fine-tuning (LoRA)

**Goal:** Have a LoRA-adapted Gemma 3n that is better at building-damage language and (optionally) at outputting the diagnosis format.

| Step | What to do | Output / acceptance |
|------|------------|----------------------|
| 3.1 | **Dataset** – Collect or create building-damage examples: (image or image URL, conversation/diagnosis). Format: e.g. image + multi-turn Q&A ending in a diagnosis (with severity + actions). Minimum: 20–50 examples; more is better. Use public datasets (e.g. building defect, damage) if available. | Dataset in a standard format (e.g. JSONL or HuggingFace dataset). |
| 3.2 | **LoRA training script** – Use Hugging Face PEFT/LoRA (or Unsloth) to fine-tune Gemma 3n E4B-it (or E2B-it) on the dataset. Config: low rank (e.g. 8–16), 1–3 epochs. Save adapter weights. | Trained adapter that can be loaded on top of base model. |
| 3.3 | **Load adapter in inference** – In the model loader (Phase 1), add support for loading base model + LoRA adapter (from a local path or env var). | Backend runs fine-tuned model when adapter path is set. |
| 3.4 | **Compare** – Run the same test image + prompt with base vs. LoRA; document or demo “before/after” for the judges. | Clear story: “Fine-tuning makes the project noticeably better.” |

---

### Phase 4: Frontend (React)

**Goal:** Technician can upload/capture a photo and have a chat-style Q&A until diagnosis appears.

| Step | What to do | Output / acceptance |
|------|------------|----------------------|
| 4.1 | **Scaffold** – Create React app (Vite or CRA). Call backend from same machine (or configurable API URL). | Frontend runs and can hit FastAPI. |
| 4.2 | **Upload/camera** – Screen to upload an image or capture from camera (e.g. `getUserMedia`). On submit, call `POST /session` with image (or create session then send image as first “message”). | First image starts the session. |
| 4.3 | **Chat UI** – Show assistant messages (observations, questions) and user replies. On “Send” (text answer), call `POST /session/{id}/message` with the text (and keep image in session). Append assistant response to the thread; if it’s a question, show input for next answer; if diagnosis, go to 4.4. | Multi-turn Q&A visible in UI. |
| 4.4 | **Diagnosis view** – When API returns `type: "diagnosis"`, show a simple report: severity, summary, recommended actions. | End-to-end flow: photo → Q&A → diagnosis on screen. |

---

### Phase 5: Integration, polish, demo

**Goal:** One machine, one flow, no slides required.

| Step | What to do | Output / acceptance |
|------|------------|----------------------|
| 5.1 | **Run everything locally** – Backend and frontend on same laptop; model loads once. Document: “Start backend (loads model), start frontend, open browser.” | Demo runs without internet (after model is cached). |
| 5.2 | **Test with real inputs** – Use 2–3 real (or stock) building-damage photos; run full flow: upload → answer 1–2 questions → get diagnosis. Fix parsing or prompt issues. | Reliable demo path. |
| 5.3 | **Short demo script** – 2–3 min: show why on-device, show one photo → Q&A → diagnosis, optionally show “this is the fine-tuned model.” | Ready for judging. |

---

### Phase 6 (optional): Voice

**Goal:** Bonus points; only if time allows.

| Step | What to do | Output / acceptance |
|------|------------|----------------------|
| 6.1 | **Voice input** – Use Gemma 3n’s native audio input: record a short clip, send as part of the multimodal prompt instead of (or in addition to) text. Expose in UI: “Speak your answer.” | Technician can answer by voice. |
| 6.2 | **Voice output (optional)** – TTS for assistant questions/diagnosis (e.g. browser Web Speech API or Gemma 3n audio out if supported). | Optional; lower priority. |

---

## 8. Implementation order summary

```
Phase 0  Environment & baseline        ✅ Done
Phase 1  Vision + single-turn API       → Model loader, POST /analyze, system prompt
Phase 2  Agentic loop (backend)         → Sessions, history, question vs diagnosis, structured parse
Phase 3  Fine-tuning (LoRA)             → Data, train, load adapter, compare
Phase 4  Frontend (React)               → Upload/camera, chat UI, diagnosis view
Phase 5  Integration & demo            → Local run, real inputs, demo script
Phase 6  Voice (optional)               → Voice in (and optionally out)
```

**Suggested 8-hour pacing (hackathon day):**

- **Hour 1:** Phase 1 (vision API + model loader + system prompt).
- **Hours 2–3:** Phase 2 (agentic loop, session state, question/diagnosis logic, structured output).
- **Hour 4:** Phase 3 (dataset + LoRA script + run training; or use a small canned dataset).
- **Hours 5–6:** Phase 4 (React: upload, chat, diagnosis view).
- **Hours 7–8:** Phase 5 (integration, testing, demo script). Optionally start Phase 6 if ahead.

---

## 9. Success criteria

- **Hackathon requirements:** Fine-tuned Gemma ✅, agentic behavior ✅, visual input ✅, genuine on-device reason ✅.
- **Demo:** One device; upload/capture photo → agent asks questions → technician answers → structured diagnosis appears; no cloud.
- **Judges:** “On-device genuinely matters”; “components connect as a system”; “fine-tuning makes it better”; “demo runs.”

---

## 10. Out of scope (for hackathon)

- User accounts, auth, persistence across devices.
- Production deployment (mobile app, app store).
- Full compliance/audit trail (we keep minimal session state in memory).
- Multiple simultaneous technicians (single-user demo is enough).

---

## 11. References

- **Handout:** `handout - candidate.docx` (organizer instructions).
- **Requirements alignment:** `REQUIREMENTS_CHECKLIST.md`.
- **Repo overview:** `README.md`.
- **Gemma:** ai.google.dev/gemma; Hugging Face: huggingface.co/google.
- **Gemma 3n:** developers.googleblog.com/en/introducing-gemma-3n-developer-guide.
