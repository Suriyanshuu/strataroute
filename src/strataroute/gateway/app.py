"""FastAPI application exposing OpenAI-compatible inference & StrataRoute ops endpoints."""

from __future__ import annotations

import asyncio
import json
import random
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from strataroute import __version__
from strataroute.config import Settings
from strataroute.gateway.orchestrator import GatewayOrchestrator
from strataroute.gateway.resilience import CircuitBreakerOpenError, RateLimitExceededError
from strataroute.ml.dataset import generate_benchmark_dataset
from strataroute.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    RoutePreviewRequest,
    RoutePreviewResponse,
)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
BENCHMARK_SUMMARY_PATH = Path("benchmarks/results/benchmark_summary.json")


def create_app(
    settings: Settings | None = None,
    orchestrator: GatewayOrchestrator | None = None,
) -> FastAPI:
    orch = orchestrator or GatewayOrchestrator(settings=settings or Settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.orchestrator = orch
        yield

    app = FastAPI(
        title="StrataRoute LLM Inference Gateway",
        version=__version__,
        description=(
            "Cost- & Latency-Aware Multi-Model LLM Inference Gateway with Learned Routing, "
            "Confidence Cascading, Semantic Caching, and Prefix-Aware Bounded-Load Scheduling."
        ),
        lifespan=lifespan,
    )
    app.state.orchestrator = orch

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    if (WEB_DIR / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(WEB_DIR / "assets")), name="assets")
    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_web_ui():
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Web UI assets not found.")
        return FileResponse(index_path)

    @app.get("/workbench.js", include_in_schema=False)
    async def serve_workbench_js():
        return FileResponse(WEB_DIR / "workbench.js", media_type="application/javascript")

    @app.get("/favicon.svg", include_in_schema=False)
    async def serve_favicon():
        return FileResponse(WEB_DIR / "favicon.svg", media_type="image/svg+xml")

    @app.get("/share.jpg", include_in_schema=False)
    async def serve_share_image():
        share_path = WEB_DIR / "share.jpg"
        if not share_path.exists():
            raise HTTPException(status_code=404, detail="Share image not generated.")
        return FileResponse(share_path, media_type="image/jpeg")

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    async def readyz():
        return {
            "status": "ready",
            "provider": orch.provider.provider_name,
            "default_policy": orch.settings.router_policy.value,
        }

    @app.get("/v1/models")
    async def list_models():
        models = [
            {
                "id": "auto",
                "object": "model",
                "owned_by": "strataroute",
                "tier": "learned-router",
            }
        ]
        for tier, spec in orch.tiers.items():
            models.append(
                {
                    "id": spec.model_id,
                    "object": "model",
                    "owned_by": orch.provider.provider_name,
                    "tier": tier.value,
                    "input_cost_per_1m": spec.input_cost_per_1m_tokens,
                    "output_cost_per_1m": spec.output_cost_per_1m_tokens,
                    "replicas": spec.replica_ids,
                }
            )
        return {"object": "list", "data": models}

    @app.post("/v1/route", response_model=RoutePreviewResponse)
    async def preview_route(req: RoutePreviewRequest):
        return orch.preview_route(req)

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    async def chat_completions(req: ChatCompletionRequest):
        try:
            if req.stream:
                return StreamingResponse(
                    orch.stream_sse(req),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )
            return await orch.complete(req)
        except RateLimitExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except CircuitBreakerOpenError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/v1/stats")
    async def stats():
        return orch.system_stats()

    @app.get("/v1/benchmarks")
    async def benchmarks():
        candidates = [
            BENCHMARK_SUMMARY_PATH,
            Path(__file__).resolve().parents[3] / "benchmarks" / "results" / "benchmark_summary.json",
        ]
        for path in candidates:
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
        raise HTTPException(
            status_code=404,
            detail="Benchmark results not generated yet. Run `uv run python benchmarks/run_benchmarks.py`.",
        )

    @app.post("/v1/simulate-burst")
    async def simulate_burst(
        n_requests: int = 20,
        router_policy: str | None = None,
        quality_threshold: float | None = None,
    ):
        """Fire a realistic mixed-difficulty burst through the live gateway for interactive demos."""
        count = max(1, min(n_requests, 60))
        rng = random.Random()
        samples = generate_benchmark_dataset(n_samples=60, seed=rng.randint(1, 10000))
        seen: list[list[ChatMessage]] = []
        requests: list[ChatCompletionRequest] = []

        for i in range(count):
            if seen and rng.random() < 0.25:
                base = rng.choice(seen)
                msgs = [
                    ChatMessage(role=m.role, content=(m.content + " ") if m.role == "user" else m.content)
                    for m in base
                ]
            else:
                msgs = samples[i % len(samples)].to_messages()
                seen.append(msgs)
            requests.append(
                ChatCompletionRequest(
                    model="auto",
                    messages=msgs,
                    max_tokens=140,
                    router_policy=router_policy,
                    quality_threshold=quality_threshold,
                    client_id=f"web-burst-{i % 4}",
                )
            )

        sem = asyncio.Semaphore(8)

        async def _run_one(req: ChatCompletionRequest) -> ChatCompletionResponse:
            async with sem:
                return await orch.complete(req)

        responses = await asyncio.gather(*(_run_one(r) for r in requests))
        return {
            "completed": len(responses),
            "cost_saved_usd": round(sum(r.routing.cost_saved_usd for r in responses), 6),
            "semantic_hits": sum(1 for r in responses if r.routing.semantic_cache_hit),
            "kv_hits": sum(1 for r in responses if r.routing.kv_cache_hit),
            "escalations": sum(1 for r in responses if r.routing.escalated),
            "stats": orch.system_stats(),
        }

    @app.get("/metrics")
    async def metrics():
        payload, content_type = orch.metrics.render_prometheus()
        return Response(content=payload, media_type=content_type)

    return app


app = create_app()


def main() -> None:
    uvicorn.run("strataroute.gateway.app:app", host="0.0.0.0", port=8000, reload=False)
