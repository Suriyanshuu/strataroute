# Deploying StrataRoute Live for $0

You can host the full **StrataRoute Web Control Plane + OpenAI-Compatible API** publicly for **$0** using either Render or Hugging Face Spaces:

## Option A — Render (Fastest, 1-Click Blueprint)
1. Sign in at [render.com](https://render.com) with GitHub.
2. Click **New → Blueprint** and select `Suriyanshuu/strataroute`.
3. Render automatically reads `render.yaml`, builds `infra/docker/Dockerfile`, runs `/healthz`, and gives you a public URL (e.g. `https://strataroute-gateway.onrender.com`).
4. *(Optional)* Add a free `GROQ_API_KEY` or `GEMINI_API_KEY` in the Render Environment tab and set `STRATAROUTE_BACKEND_MODE=hybrid`.

## Option B — Hugging Face Spaces (Always-Free 2 vCPU / 16 GB RAM)
1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) with **SDK: Docker (Blank)**.
2. Push this repo with `deploy/huggingface/Dockerfile` copied to the Space root `Dockerfile` (listening on port `7860`).
3. Add optional `GROQ_API_KEY` / `GEMINI_API_KEY` in Space **Settings → Repository Secrets**.
