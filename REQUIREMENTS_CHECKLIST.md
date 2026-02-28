# Hackathon Requirements vs Our Project

From **Google DeepMind × InstaLILY On-Device AI Hackathon** handout. This keeps us aligned with organizer expectations.

---

## Must-have components

| # | Organizer requirement | Our project | Status |
|---|------------------------|-------------|--------|
| 1 | **Fine-tuned on-device Gemma** – Model adapted to your task via fine-tuning (LoRA, etc.). "Sometimes a model adapted to your domain will outperform a general-purpose model." | Gemma 3n E4B-it; plan: LoRA on building damage data | ⚠️ **Gap:** Base model runs; fine-tuning not yet done. Need LoRA pipeline. |
| 2 | **Agentic behavior** – System takes **autonomous actions** toward goals (decides and acts). FunctionGemma or Gemma 3 native function calling for agentic loops. | Agent decides: ask one more question vs. produce final diagnosis. Loop: image → observe → question or diagnose. | ⚠️ **Gap:** Design done; loop not implemented in code. |
| 3 | **Visual input** – Camera, video, or screen feeding into the system, connected to what the agent does. | Technician photo of building issue (crack, water, mold, electrical, etc.) → model analyzes image. | ✅ Test script: image + prompt → response. Need to wire into agent loop + UI. |
| 4 | **Genuine reason it runs on-device** | Confidential client data; no signal in basements/tunnels/remote sites; real-time, low-latency feedback. | ✅ Documented in README. |

---

## Optional bonus

| # | Requirement | Our project | Status |
|---|-------------|-------------|--------|
| 5 | **Voice input and/or output** | Gemma 3n supports native audio (160 ms chunks). | 🔲 Not implemented; add if time. |

---

## What a great submission looks like (handout)

- **Real reason it runs on-device** → ✅ We have this.
- **Components work together as a system** → Vision drives what the agent asks and when it diagnoses. ⚠️ Need to implement the loop.
- **Fine-tuning that makes the project noticeably better** → ⚠️ Need to run LoRA on building-damage data and show improvement.
- **Live demo that actually runs** → ✅ Goal: end-to-end flow runs on one machine.
- **Voice natural and adds value (if included)** → Bonus.

---

## Being realistic about 8 hours (handout)

- **LoRA on smaller Gemma** can finish in **under an hour** → Plan ~1 h for LoRA on building damage (E4B-it or E2B-it).
- **Middle of day:** Wire up **agent loop** and **vision pipeline**.
- **Last couple hours:** **Integration and testing** with real inputs.
- "A focused prototype that works live will always be more compelling than something ambitious explained with slides."

---

## Model choices (handout – we’re aligned)

- **Gemma 3** – Most capable; 4B or 12B by GPU. Images + text.
- **Gemma 3n** – On-device optimized; **text, image, audio, video** in one model. We use **E4B** (MobileNet-V5 for vision). ✅
- **FunctionGemma** – Tiny, for function calling; optional for tool use in the agent.
- **PaliGemma 2** – Dedicated vision if we needed detection/segmentation; we don’t need it for our use case.

Fine-tune with: Hugging Face, Unsloth, Keras, NeMo. Deploy: LM Studio, Ollama, llama.cpp, LiteRT-LM, MLX, etc. We use **Hugging Face Transformers** for load + run (and will add LoRA via HF/Unsloth).

---

## Summary: same page

1. **We meet** visual input (image), on-device rationale, and Gemma family (Gemma 3n E4B).
2. **We must add**
   - **Fine-tuning:** LoRA on building-damage (or similar) data so the model is “adapted to your task.”
   - **Agentic loop:** Code that analyzes image → autonomously chooses “ask next question” or “output diagnosis” → acts (ask or report).
3. **Nice to have:** Voice in/out via Gemma 3n audio.
4. **Demo:** Focus on a working live flow (photo → agent Q&A → diagnosis) rather than extra features.

I can next: (a) sketch the agentic loop in code (backend), (b) add a LoRA fine-tuning script/plan, or (c) both in order. Say which you prefer.
