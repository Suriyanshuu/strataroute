# StrataRoute

**Cost- & Latency-Aware Multi-Model LLM Inference Gateway with Learned Routing, Prefix-Aware Bounded-Load Scheduling, and Cloud-Native Autoscaling**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-OpenAI%20Compatible-009688.svg)](https://fastapi.tiangolo.com/)
[![Kubernetes + KEDA](https://img.shields.io/badge/Kubernetes-KEDA%20Autoscaling-326CE5.svg)](https://keda.sh/)
[![Terraform](https://img.shields.io/badge/Terraform-AWS%20IaC-7B42BC.svg)](https://www.terraform.io/)

StrataRoute is an end-to-end **ML Systems (MLSys) + Cloud Computing** inference gateway that solves the core serving trilemma of production LLMs: **quality vs. inference cost vs. tail latency (TTFT)**.

Instead of routing every request to an expensive frontier model or relying on brittle prompt-length heuristics, StrataRoute combines:

1. **Dual-Head Calibrated ML Router (`CalibratedMLRouter`)**: Predicts calibrated success probabilities $P(\text{small succeeds} \mid x)$ and $P(\text{medium succeeds} \mid x)$ in **~2 ms** using word/char n-gram TF-IDF + 20 structural/task features with Platt calibration, letting operators sweep the Cost–Accuracy Pareto frontier dynamically at runtime.
2. **Online Contextual Bandit (`LinUCBBanditRouter`)**: Disjoint LinUCB with $O(d^2)$ Sherman-Morrison rank-1 inverse updates for online adaptation under workload drift.
3. **Confidence-Based Cascading**: Automatically detects low-confidence, hedging, or structurally incomplete responses from smaller tiers and escalates to a stronger tier.
4. **Prefix-Aware Consistent Hashing with Bounded Loads**: Routes requests sharing system prompts to warm KV-cache replicas while capping replica load at $\lceil (1 + \varepsilon)\cdot \text{avg\_load} \rceil$ to eliminate hotspot tail-latency spikes.
5. **Semantic Response Cache**: Sub-millisecond cosine similarity lookup backed by Redis (with transparent in-memory LRU/TTL fallback).
6. **Cloud-Native Production Stack**: OpenAI-compatible SSE streaming FastAPI gateway, thundering-herd-safe async Circuit Breaker, per-client Token-Bucket rate limiter, Prometheus/Grafana dashboards, **Kubernetes + KEDA** autoscaling on inference queue depth & p95 TTFT, and **Terraform AWS IaC**.

---

## System Architecture

```mermaid
flowchart LR
    Client["Client / OpenAI SDK"] --> RL["Token-Bucket Rate Limiter"]
    RL --> SC["Semantic Cache (Redis + Cosine Sim)"]
    SC -- "Hit (~1.2ms, $0)" --> Client
    SC -- "Miss" --> Router["Learned Query-Complexity Router\n(Calibrated ML / LinUCB Bandit)"]
    Router --> Ring["Prefix-Aware Bounded-Load\nConsistent Hash Ring (1.25x cap)"]
    Ring --> CB["Async Circuit Breaker\n(Single-Probe HALF_OPEN)"]
    CB --> Providers["Multi-Tier Inference Backends\nSmall (8B) / Medium (32B) / Large (70B)\nGroq · Gemini · OpenRouter · Simulator"]
    Providers --> Cascade{"Confidence Cascade\nVerifier"}
    Cascade -- "Low Confidence" --> Ring
    Cascade -- "Verified" --> Client
    Providers -. "Queue Depth + TTFT" .-> Prom["Prometheus + Grafana"]
    Prom -. "Custom Metrics" .-> KEDA["Kubernetes KEDA Autoscaler"]
```

---

## Benchmark Highlights (Reproducible)

Run `uv run python benchmarks/run_benchmarks.py` to regenerate all results and plots in `benchmarks/results/`.

### 1. Cost vs. Accuracy Pareto Frontier (`n=600` Holdout)

| Policy | Holdout Accuracy | Cost Savings vs. Always-Large | Small / Med / Large Split | Router Overhead |
| :--- | :---: | :---: | :---: | :---: |
| **Always-Large (Quality Ceiling)** | 99.33% | 0.0% | 0 / 0 / 100% | 0.05 ms |
| **Always-Small (Cost Floor)** | 57.33% | 94.7% | 100 / 0 / 0% | 0.05 ms |
| **Heuristic Length Router (Baseline, $\tau=0.72$)** | 64.17% | 72.1% | 68 / 16 / 16% | 0.05 ms |
| **StrataRoute Calibrated ML ($\tau=0.72$)** | **89.50%** | **55.1%** | 56 / 23 / 21% | 1.93 ms |
| **StrataRoute Calibrated ML ($\tau=0.94$, $\ge 95\%$ quality target)** | **95.17%** | **48.1%** | 4 / 75 / 22% | 1.97 ms |
| **LinUCB Contextual Bandit** | **97.17%** | **33.9%** | 5 / 58 / 38% | 0.06 ms |

* **Calibration Quality**: Small-tier head **ROC-AUC = 0.9019** (ECE = 0.0551); Medium-tier head **ROC-AUC = 0.9295** (ECE = 0.0496).
* At the **$\ge 95\%$ of Always-Large accuracy** threshold, StrataRoute saves **48.09%** of inference cost whereas the naive length-based heuristic achieves **0.0%** (fails on short-but-hard proofs/algorithms and long-but-easy summaries).

![Cost vs Accuracy Pareto Frontier](benchmarks/results/pareto_frontier.png)

### 2. Router Architecture Ablation (4 ML Families on Same Holdout)

| Router Architecture | Small ROC-AUC | Med ROC-AUC | Small ECE (↓) | Acc ($\tau=0.72$) | Cost Saved @ $\ge 95\%$ Quality | p95 Latency (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Heuristic Length (Baseline)** | 0.5655 | 0.5289 | 0.3063 | 64.17% | 0.0% | 0.14 ms |
| **Structural-Only GBDT (Platt)** | 0.9040 | 0.9331 | 0.0668 | 89.00% | 46.4% | 187.95 ms |
| **Dense SVD(96) + Neural MLP** | 0.8910 | 0.9274 | 0.0676 | 89.17% | 47.7% | **2.41 ms** |
| **StrataRoute Calibrated ML (TF-IDF+Struct)** | **0.9019** | **0.9295** | **0.0551** | **89.50%** | **48.1%** | 6.46 ms |

* **Key MLSys Takeaway:** Although `HistGradientBoostingClassifier` matches linear ROC-AUC, its **188 ms p95** single-row inference overhead erodes small-tier TTFT savings. StrataRoute's calibrated sparse+structural router achieves the **lowest ECE (0.0551)** and **highest savings at $\ge 95\%$ quality (48.1%)** at **29× lower tail routing overhead**.

![Router Architecture Ablation](benchmarks/results/router_architecture_ablation.png)

### 3. Prefix-Aware Bounded-Load KV-Cache Ablation (`n=1,200` Zipfian Bursts, 4 Replicas)

| Load Balancer | KV-Cache Hit Rate | p50 TTFT | p95 TTFT | p99 TTFT | Avg Peak Load Imbalance |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Round-Robin** | 71.75% | 61.2 ms | 180.0 ms | 180.0 ms | 1.00x |
| **Unbounded Prefix Hash** | 97.33% | 61.2 ms | 1,040.1 ms | 1,377.7 ms | 2.34x |
| **StrataRoute Bounded-Load (1.25x)** | **87.58%** | **61.2 ms** | **180.0 ms** | **180.0 ms** | **1.24x** |

* Captures **+15.8 percentage points** higher KV-cache locality than Round-Robin while eliminating the **5.8x tail TTFT explosion** caused by naive unbounded prefix hashing under tenant hotspots.

![KV-Cache Ablation](benchmarks/results/kv_cache_ablation.png)

### 4. End-to-End Bursty Traffic Load Test (`n=240`, Concurrency = 16)

| Stack | p50 TTFT | p95 TTFT | p99 TTFT | Cost Savings | Semantic Cache Hit Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Always-Large Baseline** | 794.7 ms | 1,733.0 ms | 1,785.9 ms | 0.0% | 0.0% |
| **StrataRoute Full Stack** | **1.2 ms** | **143.1 ms** | **339.8 ms** | **81.4%** | **50.8%** |

![Burst Latency Breakdown](benchmarks/results/burst_latency_breakdown.png)

---

## Quickstart ($0 Local or Free-Tier Cloud APIs)

### 1. Setup & Train the Router

```bash
uv sync --python 3.12 --extra dev --extra dashboard
uv run python -m strataroute.ml.train
```

### 2. Start the Gateway & Built-In Web Control Plane

```bash
# Default: calibrated simulator mode (zero API keys required)
uv run uvicorn strataroute.gateway.app:app --host 0.0.0.0 --port 8000 --reload

# Open the Web Control Plane in your browser:
#   http://localhost:8000       (Live Router Workbench, Hash Ring Topology, Benchmarks)
#   http://localhost:8000/docs  (OpenAPI / Swagger)
#   http://localhost:8000/metrics (Prometheus)

# Or use $0 free-tier cloud APIs (Groq, Google Gemini, or OpenRouter):
export STRATAROUTE_BACKEND_MODE=groq
export GROQ_API_KEY="gsk_..."
uv run uvicorn strataroute.gateway.app:app --port 8000
```

Test a live routed request:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [
      {"role": "system", "content": "You are a concise assistant."},
      {"role": "user", "content": "Prove there are infinitely many primes congruent to 3 mod 4."}
    ]
  }' | python3 -m json.tool
```

### 3. Launch the Interactive Ops & Routing Playground Dashboard

```bash
uv run streamlit run src/strataroute/dashboard/app.py
```

### 4. Run Full Observability Stack via Docker Compose

```bash
docker compose -f infra/docker/docker-compose.yml up --build -d
# Gateway:    http://localhost:8000/docs
# Prometheus: http://localhost:9090
# Grafana:    http://localhost:3000  (admin / strataroute)
```

### 5. Run Tests, Linting, Benchmarks & Cloud Validation

```bash
uv run ruff check src tests benchmarks
uv run pytest -v
uv run python benchmarks/run_benchmarks.py
terraform -chdir=infra/terraform fmt -check -recursive
```

### 6. Evaluate on Real Public Benchmarks (MMLU + GSM8K) with $0 Free APIs

```bash
# Run real GSM8K + MMLU evaluation against $0 free Groq or Google Gemini APIs:
export GROQ_API_KEY="gsk_..."
uv run python benchmarks/eval_real_llms.py --provider groq --limit 60

# Retrain StrataRoute's Calibrated ML Router directly on your recorded real-LLM trace:
uv run python -m strataroute.ml.train --dataset artifacts/real_llm_eval_trace.jsonl
```

### 7. Deploy Live for $0 (1-Click Render Blueprint or Hugging Face Spaces)

* **Render.com (Free Tier):** Connect this repo on [render.com](https://render.com) → **New Blueprint** (reads [`render.yaml`](render.yaml) automatically).
* **Hugging Face Spaces (Always-Free 2 vCPU / 16 GB RAM):** See [`deploy/huggingface/DEPLOY.md`](deploy/huggingface/DEPLOY.md) and [`deploy/huggingface/Dockerfile`](deploy/huggingface/Dockerfile).

---

## Cloud-Native & Infrastructure Layout

* [`infra/docker/`](infra/docker/): Multi-stage Python 3.12 `Dockerfile`, `docker-compose.yml` (Gateway + Redis + Prometheus + pre-provisioned Grafana dashboard).
* [`infra/k8s/`](infra/k8s/): Kubernetes Deployment (pod anti-affinity, readiness/liveness probes, non-root security context), Redis cache, `ServiceMonitor`, and **KEDA `ScaledObject`** autoscaling on Prometheus `strataroute_active_queue_depth` and `p95_ttft_seconds`.
* [`infra/terraform/`](infra/terraform/): AWS free-tier friendly IaC provisioning an isolated multi-AZ VPC, Security Groups, versioned encrypted S3 artifact bucket, immutable ECR repo with image scanning, least-privilege IAM task role, and CloudWatch log retention.
* [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md): Paper-style technical report covering formulation, algorithms, ablations, and production tradeoffs.
