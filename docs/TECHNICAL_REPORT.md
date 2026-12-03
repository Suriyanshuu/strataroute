# StrataRoute: Cost- and Latency-Aware Multi-Model LLM Inference Routing with Bounded-Load Prefix Scheduling

**Technical Report — ML Systems & Cloud-Native AI Infrastructure**

---

## Abstract

Deploying Large Language Models (LLMs) at scale forces a steep tradeoff between response quality, per-token inference cost, and tail Time-to-First-Token (TTFT) latency. Static routing to frontier 70B+ models wastes compute on routine summarization, extraction, and factual queries, while naive prompt-length heuristics misclassify short, high-complexity reasoning tasks and long, low-complexity formatting tasks. Furthermore, standard stateless round-robin load balancers destroy prefix KV-cache locality on modern serving engines (vLLM / SGLang), whereas naive prefix hashing induces severe hotspot queueing under skewed multi-tenant traffic.

We present **StrataRoute**, an end-to-end cloud-native inference gateway that unifies four complementary mechanisms: (1) a **dual-head Platt-calibrated query-complexity router** ($\approx 2\text{ ms}$ CPU inference) paired with a **Disjoint LinUCB contextual bandit** for online adaptation; (2) **confidence-based cascading** to recover from misrouted hard queries; (3) **prefix-aware consistent hashing with bounded loads** ($\text{cap} = \lceil 1.25 \cdot \bar{L} \rceil$) to preserve KV-cache reuse without hotspot tail spikes; and (4) **semantic caching** and **KEDA queue-depth/TTFT autoscaling**. On a stratified 600-prompt holdout benchmark, StrataRoute reduces inference cost by **48.1%** while preserving **$\ge 95\%$** of Always-Large accuracy (where a length heuristic achieves **0.0%**). Under Zipfian multi-tenant bursts, bounded-load prefix hashing lifts KV-cache hit rate from **71.8% to 87.6%** while cutting p95 TTFT by **82.7%** relative to unbounded prefix hashing (**1,040 ms $\to$ 180 ms**).

---

## 1. Problem Formulation

Given an incoming chat request $x$ with shared system prefix $p(x)$ and a hierarchy of serving tiers $\mathcal{M} = \{\text{small}, \text{medium}, \text{large}\}$ with per-token cost $c_m(x)$ and expected quality $q_m(x) \in \{0, 1\}$, StrataRoute seeks a routing policy $\pi(x) \in \mathcal{M}$ and replica assignment $r(p(x))$ that jointly:

$$\min_{\pi, r} \; \mathbb{E}_x\left[c_{\pi(x)}(x)\right] \quad \text{subject to} \quad \mathbb{E}_x\left[q_{\pi(x)}(x)\right] \ge (1 - \delta) \cdot Q_{\text{large}}, \quad \text{TTFT}_{p95}(r) \le \tau_{\text{SLA}}$$

This formulation separates two coupled systems challenges:
1. **Model Selection (AI Core):** Estimating calibrated tier success probabilities $P(q_m(x)=1 \mid x)$ cheaply enough that routing overhead is negligible ($< 2\text{ ms}$) compared to LLM prefill ($50\text{–}300\text{ ms}$).
2. **Replica Scheduling & Elasticity (Cloud Core):** Maximizing prefix KV-cache hit rate across stateful GPU replicas while bounding queueing latency under skewed bursts.

---

## 2. System Design & Algorithms

### 2.1 Dual-Head Calibrated Query-Complexity Router
Rather than training a single opaque 3-class classifier (which freezes the cost-accuracy operating point at training time), `CalibratedMLRouter` fits two independent probability heads:
- $h_{\text{small}}(x) \approx P(q_{\text{small}}(x) = 1 \mid x)$
- $h_{\text{medium}}(x) \approx P(q_{\text{medium}}(x) = 1 \mid x)$

**Feature Representation:** Each prompt is mapped to a hybrid sparse-dense representation combining:
- Sublinear word n-grams $(1,2)$ and character-boundary n-grams $(3,5)$ capturing domain vocabulary (proof terminology, SQL/code syntax, summarization cues), and
- **20 standardized structural features** (log token/line counts, lexical diversity, code fence & syntax density, mathematical operator/symbol density, explicit reasoning vs. simple-task cue balance, multi-part item counts, system-prompt ratio).

Each head uses class-balanced L2-regularized Logistic Regression wrapped in 5-fold cross-validated **Platt sigmoid calibration** (`CalibratedClassifierCV`). Because probabilities are well-calibrated ($\text{ECE} \approx 0.05$), operators adjust a single runtime slider $\tau \in [0, 1]$ to sweep the entire Cost–Accuracy Pareto frontier without retraining.

### 2.2 Online Contextual Bandit (`LinUCBBanditRouter`)
Offline routers degrade when production traffic drifts. StrataRoute includes a **Disjoint LinUCB** policy over the normalized structural context vector $\phi(x) \in \mathbb{R}^{d+1}$ optimizing cost-penalized reward:

$$r_t = q_t - \lambda \cdot \tilde{c}(a_t), \qquad a_t = \arg\max_{a \in \mathcal{M}} \left(\hat{\theta}_a^\top \phi(x_t) + \alpha \sqrt{\phi(x_t)^\top A_a^{-1} \phi(x_t)}\right)$$

Instead of inverting $A_a \in \mathbb{R}^{(d+1)\times(d+1)}$ in $O(d^3)$ per update, StrataRoute maintains $A_a^{-1}$ directly via **Sherman-Morrison rank-1 updates** in $O(d^2)$ time ($0.055\text{ ms}$ average routing latency):

$$A_a^{-1} \leftarrow A_a^{-1} - \frac{(A_a^{-1} \phi)(\phi^\top A_a^{-1})}{1 + \phi^\top A_a^{-1} \phi}$$

### 2.3 Confidence-Based Cascading
When `enable_cascade=true`, responses from `small` or `medium` tiers pass through a lightweight verifier inspecting logprob confidence (when available), hedging/refusal markers, and structural compliance (requested code blocks or JSON). Low-confidence outputs automatically escalate one tier up (`small -> medium -> large`), providing a safety net against false-positive cheap routes.

### 2.4 Prefix-Aware Consistent Hashing with Bounded Loads
In serving engines like vLLM and SGLang with Automatic Prefix Caching, routing consecutive requests sharing a long system prompt to the *same* GPU replica avoids recomputing the prefix KV cache (reducing prefill latency by $2.5\text{–}3\times$). However, pure consistent hashing suffers catastrophic tail latency when a single popular tenant saturates one replica.

StrataRoute implements **Bounded-Load Consistent Hashing** (Mirrokni, Thorup & Zadimoghaddam) over a 64-virtual-node Ketama ring keyed by `SHA-256(system_prefix)`:
- Compute dynamic per-replica capacity cap: $C = \lceil (1 + \varepsilon) \cdot (L_{\text{total}} + 1) / N \rceil$ with $\varepsilon = 0.25$.
- Walk clockwise from `hash(prefix)` and assign the first replica with active load $< C$.
- Under normal traffic, requests stick to their warm KV-cache home replica; during tenant hotspots, excess load spills deterministically to the immediate clockwise neighbor, warming only one additional replica instead of thrashing the whole cluster.

### 2.5 Resilience & Cloud-Native Autoscaling
- **Thundering-Herd-Safe Async Circuit Breaker:** Protects each tier (`CLOSED -> OPEN -> HALF_OPEN`). Uses an `asyncio.Lock` during `HALF_OPEN` so strictly **one** probe coroutine tests a recovering upstream API rather than stampeding it.
- **KEDA Autoscaling on Inference Signals:** Standard Kubernetes CPU HPA reacts too slowly for I/O-bound LLM gateways and GPU queues. Our `ScaledObject` (`infra/k8s/keda-scaledobject.yaml`) scales pods from 2 to 12 directly on Prometheus `sum(strataroute_active_queue_depth)` and `histogram_quantile(0.95, rate(strataroute_ttft_seconds_bucket[1m]))`.

---

## 3. Experimental Evaluation

All benchmarks are reproducible via `uv run python benchmarks/run_benchmarks.py` and persisted in `benchmarks/results/benchmark_summary.json`.

### 3.1 Calibration & Cost–Accuracy Pareto Frontier (`n=600` Holdout)

| Metric | Small-Tier Head | Medium-Tier Head |
| :--- | :---: | :---: |
| ROC-AUC | **0.9019** | **0.9295** |
| Brier Score | 0.1040 | 0.0807 |
| Expected Calibration Error (ECE) | **0.0551** | **0.0496** |

Across thresholds $\tau \in [0.15, 0.98]$:
- **At $\tau = 0.72$**: Calibrated ML reaches **89.50% accuracy** with **55.07% cost savings**, vs. **64.17% accuracy** for the Heuristic Length Router (+25.3 percentage points).
- **At $\ge 95\%$ of Always-Large Quality ($\ge 94.36\%$)**: Calibrated ML reaches **95.17% accuracy** with **48.09% cost savings** ($\tau = 0.94$), while the Heuristic Router reaches **0.0% savings** (its highest accuracy at $\tau=0.98$ is only 89.17%).
- **LinUCB Bandit**: Achieves **97.17% accuracy** at **33.91% cost savings** in **0.055 ms/request**.

### 3.2 Router Architecture Ablation (Quality vs. Calibration vs. Routing Overhead)

To validate our choice of routing architecture, we benchmarked four model families on the identical `n=600` holdout split:

| Architecture | Small ROC-AUC | Med ROC-AUC | Small ECE (↓) | Saved @ $\ge 95\%$ Quality | p50 / p95 Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Heuristic Length | 0.5655 | 0.5289 | 0.3063 | 0.0% | 0.03 / 0.14 ms |
| Structural-Only GBDT (Platt) | 0.9040 | 0.9331 | 0.0668 | 46.4% | 42.5 / 188.0 ms |
| Dense SVD(96) + Neural MLP | 0.8910 | 0.9274 | 0.0676 | 47.7% | 1.72 / **2.41 ms** |
| **StrataRoute Calibrated ML (TF-IDF+Struct)** | **0.9019** | **0.9295** | **0.0551** | **48.1%** | 3.71 / 6.46 ms |

**Architectural Finding:** Tree-based GBDT achieves strong discrimination on the 20 structural cues alone, but its single-request CPU ensemble latency (**188 ms p95**) violates the sub-10 ms budget required to keep small-tier TTFT competitive. Both `Dense SVD(96) + Neural MLP` and `Calibrated ML (TF-IDF+Struct)` operate in single-digit milliseconds, with `Calibrated ML` delivering the tightest probability calibration (`ECE = 0.0551`) and highest cost reduction (`48.1%`) at the 95% quality target.

### 3.3 KV-Cache Locality vs. Hotspot Tail Latency (`n=1,200` Requests, 4 Replicas)

Under Zipfian ($\alpha=1.25$) tenant system-prompt traffic with 16-way burst concurrency:
- **Round-Robin** keeps load perfectly balanced (1.00x) and p95 TTFT at 180.0 ms, but fragments prefix caches (**71.75% hit rate**).
- **Unbounded Prefix Hash** maximizes KV hits (**97.33%**), but hotspots push peak replica load to **2.34x average**, blowing up p95 TTFT to **1,040.1 ms** and p99 TTFT to **1,377.7 ms**.
- **StrataRoute Bounded-Load (1.25x)** achieves **87.58% KV hit rate** while keeping peak imbalance at **1.24x** and p95/p99 TTFT flat at **180.0 ms** (**82.7% tail latency reduction** vs. unbounded hashing).

### 3.4 End-to-End Bursty Traffic Evaluation (`n=240`, Concurrency = 16)

Combining learned routing, semantic caching (25% paraphrased repeats), confidence cascading, and bounded-load prefix scheduling cuts:
- **p95 TTFT**: `1,733.0 ms` $\to$ `143.1 ms` (**-91.7%**)
- **p99 TTFT**: `1,785.9 ms` $\to$ `339.8 ms` (**-81.0%**)
- **Total Inference Cost**: `$0.0343` $\to$ `$0.0064` (**-81.4%**)

---

## 4. Limitations & Future Work

1. **Synthetic + Free-Tier Trace Calibration:** While StrataRoute supports real Groq, Gemini, and OpenRouter free-tier inference and custom JSONL evaluation logs (`load_jsonl_dataset`), the bundled offline benchmark uses calibrated difficulty curves rather than live 70B GPU cluster traces. Plugging in full Chatbot Arena / MMLU-Pro / LiveCodeBench preference logs is a one-command retraining step (`strataroute-train`).
2. **Semantic Cache Embeddings:** The default zero-dependency signed-hashing embedder runs in ~0.15 ms on CPU and handles lexical/near-duplicate matches well, but dense bi-encoders (`bge-small-en-v1.5` / `all-MiniLM-L6-v2` via the optional `[embeddings]` extra) improve recall on distant semantic paraphrases at ~5–8 ms CPU latency.
3. **True Disaggregated Prefill/Decode & Speculative Decoding:** Extending the prefix ring to report live GPU KV-cache block occupancy directly from vLLM's `/metrics` endpoint (instead of gateway-side LRU approximation) would further tighten scheduling accuracy under heterogeneous context lengths.
