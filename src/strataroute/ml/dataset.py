"""Stratified benchmark dataset generator and JSONL loader for router training & evaluation.

Models realistic multi-tier LLM performance across 6 task families where prompt length alone
is a poor predictor of difficulty (e.g., short hard proofs/algorithms vs. long easy summaries).
Also supports loading real evaluation traces exported from MMLU / GSM8K / HumanEval / Arena.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from strataroute.schemas import ChatMessage


@dataclass(frozen=True)
class RoutingExample:
    prompt: str
    system_prompt: str
    domain: str
    difficulty: float  # latent ground-truth difficulty in [0, 1]
    small_correct: int  # 1 if small tier (8B) meets quality bar
    medium_correct: int  # 1 if medium tier (32B) meets quality bar
    large_correct: int  # 1 if large tier (70B) meets quality bar
    est_output_tokens: int

    def to_messages(self) -> list[ChatMessage]:
        msgs: list[ChatMessage] = []
        if self.system_prompt:
            msgs.append(ChatMessage(role="system", content=self.system_prompt))
        msgs.append(ChatMessage(role="user", content=self.prompt))
        return msgs


_SYSTEM_PROFILES = [
    "You are a concise, accurate AI assistant.",
    "You are a senior distributed systems engineer. Provide clear, verified technical answers.",
    "You are a helpful customer support agent for an enterprise cloud platform. Always be polite and factual.",
    "You are an expert competitive programmer and formal mathematics tutor.",
    "You are a structured data extraction engine. Output valid JSON without extra commentary.",
]

# Easy factual / classification / rewrite templates (both short AND intentionally long!)
_FACTUAL_TOPICS = [
    ("France", "Paris"), ("Japan", "Tokyo"), ("HTTP 404", "Not Found"),
    ("TCP", "Transmission Control Protocol"), ("DNS", "Domain Name System"),
    ("photosynthesis", "converting sunlight into chemical energy"),
    ("Git rebase", "reapplying commits onto a new base"),
    ("Docker container", "lightweight isolated runtime environment"),
    ("SQL INNER JOIN", "matching rows present in both tables"),
    ("REST API", "stateless HTTP resource architecture"),
    ("Python list comprehension", "concise syntax for creating lists"),
    ("SSH", "Secure Shell protocol"), ("TLS", "Transport Layer Security"),
    ("JSON", "JavaScript Object Notation"), ("CPU cache", "high-speed memory near the processor"),
]

_LONG_EASY_PASSAGES = [
    (
        "Last quarter, the retail analytics team migrated 14 regional dashboards from legacy CSV exports "
        "to automated daily reports. Store managers reported faster load times and fewer manual formatting "
        "errors across the Midwest and Northeast branches. Customer satisfaction scores improved slightly "
        "from 4.2 to 4.4 out of 5.0 while support ticket volume dropped by 12 percent during the holiday rush. "
        "The team plans to onboard the remaining five warehouses next month after completing staff training "
        "and updating the internal onboarding checklist for new analysts."
    ),
    (
        "The municipal transit authority announced schedule adjustments for routes 14, 22, and 38 beginning "
        "Monday morning. Express buses will depart every ten minutes during peak weekday commuting hours "
        "between 7:00 AM and 9:30 AM, and every twenty minutes during midday service. Weekend schedules remain "
        "unchanged except for additional evening shuttles serving the downtown museum district and waterfront park."
    ),
    (
        "Our annual engineering offsite took place in Portland with 48 attendees across platform, mobile, "
        "and product design groups. Morning sessions covered Q3 roadmap priorities, onboarding improvements, "
        "and incident retrospective practices, while afternoon workshops focused on API documentation clarity "
        "and reducing flaky end-to-end tests in staging environments."
    ),
]

_MEDIUM_TASKS = [
    "Write a Python function to parse nginx access logs, compute p95 latency per endpoint, and handle malformed lines cleanly.",
    "Compare B-Trees vs LSM-Trees for write-heavy time-series workloads, including compaction overhead and read amplification.",
    "Explain how PostgreSQL MVCC handles repeatable read isolation and when serialization anomalies can still occur.",
    "Implement a thread-safe LRU cache in Python with TTL expiration and O(1) get/put operations.",
    "Write an SQL query using window functions to compute a 7-day rolling retention rate per signup cohort.",
    "Given a Kubernetes Deployment experiencing OOMKilled pods under burst load, outline a systematic debugging checklist.",
    "Convert this recursive dynamic programming solution for coin change into an iterative bottom-up O(n) space version.",
    "Explain how RoPE (Rotary Position Embeddings) differs from learned absolute positional encodings in Transformers.",
    "Design a token-bucket rate limiter backed by Redis Lua scripts to avoid race conditions across API replicas.",
    "Analyze why KV-cache memory grows linearly with sequence length and batch size, and how GQA mitigates it.",
    "Write a PyTorch custom Dataset and DataLoader collate_fn for variable-length padded sequences with attention masks.",
    "Explain how Terraform state locking works with S3 and DynamoDB and how to recover from a stale lock.",
]

# Short AND long hard prompts (traps for naive length heuristics!)
_SHORT_HARD_TASKS = [
    "Prove that there are infinitely many primes congruent to 3 mod 4.",
    "Prove that the Halting Problem is undecidable via diagonalization.",
    "Find all integers n >= 1 such that n^2 + 3n + 1 divides n^3 + 2n^2 + 1.",
    "Design a lock-free multi-producer ring buffer and prove linearizability.",
    "Prove the FLP impossibility theorem intuition for asynchronous consensus with one faulty process.",
    "Derive the closed-form KKT conditions for L1-regularized logistic regression.",
    "Construct a counterexample showing greedy scheduling fails for weighted interval scheduling, then prove DP optimality.",
    "Find the expected number of flips of a biased coin (p) to observe the pattern HTHH using a Markov chain.",
    "Given an unweighted directed graph, prove why Tarjan's SCC algorithm runs in O(V + E) and identify subtle lowlink bugs.",
    "Prove that consistent hashing with bounded load (1+epsilon) achieves O(1/epsilon^2) expected probe length.",
    "Evaluate the integral of ln(x)/(1 + x^2) from 0 to infinity rigorously.",
    "Show why naive Speculative Decoding preserves the exact target distribution p(x) via rejection sampling.",
]

_LONG_HARD_TASKS = [
    (
        "Design a multi-region, fault-tolerant distributed LLM inference serving architecture on Kubernetes. "
        "Your design must address:\n"
        "1. Prefix-aware routing to maximize vLLM KV-cache reuse without creating hotspot replicas.\n"
        "2. Custom autoscaling metrics (queue depth, KV-cache pressure, p95 TTFT) instead of CPU utilization.\n"
        "3. Graceful preemption handling on spot GPU instances with zero dropped streaming SSE connections.\n"
        "4. Formal latency budget and tradeoff analysis between throughput batching and tail latency."
    ),
    (
        "Debug the following subtle concurrency race condition in an async Python circuit breaker and rewrite it:\n"
        "```python\n"
        "async def call(self, fn):\n"
        "    if self.state == 'OPEN' and time.time() - self.opened_at > self.timeout:\n"
        "        self.state = 'HALF_OPEN'\n"
        "    if self.state == 'OPEN': raise CircuitOpen()\n"
        "    try:\n"
        "        res = await fn()\n"
        "        self.failures = 0\n"
        "        self.state = 'CLOSED'\n"
        "        return res\n"
        "    except Exception:\n"
        "        self.failures += 1\n"
        "        if self.failures >= self.threshold: self.state = 'OPEN'; self.opened_at = time.time()\n"
        "        raise\n"
        "```\n"
        "Explain the thundering-herd probe flaw in HALF_OPEN, prove how a semaphore + atomic transition fixes it, "
        "and provide complete edge-case unit tests."
    ),
    (
        "Consider a multi-armed contextual bandit router selecting among K model tiers with feature vector x in R^d. "
        "Derive the Disjoint LinUCB update equations using Sherman-Morrison rank-1 matrix updates for O(d^2) per-step "
        "complexity instead of O(d^3) matrix inversion. Then analyze regret bounds when cost-weighted reward "
        "r_t = q_t - lambda * c_t experiences non-stationary workload drift."
    ),
    (
        "We observe p99 TTFT spiking from 180ms to 4.2s on a 4-node vLLM cluster whenever batch requests contain "
        "heterogeneous context lengths (500 tokens mixed with 16k-token RAG prompts). Derive mathematically how "
        "prefill-decode interference causes head-of-line blocking, compare chunked prefill vs disaggregated prefill/decode "
        "architectures, and write the scheduling pseudocode with memory admission control."
    ),
]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + (2.718281828459045 ** (-x)))


def generate_benchmark_dataset(n_samples: int = 1800, seed: int = 42) -> list[RoutingExample]:
    """Generate a reproducible stratified dataset across 6 difficulty & length regimes."""
    rng = random.Random(seed)
    examples: list[RoutingExample] = []

    for i in range(n_samples):
        bucket = rng.choices(
            [
                "factual_short",
                "summary_long_easy",
                "classification_extract",
                "medium_coding_sys",
                "hard_short_proof",
                "hard_long_design",
            ],
            weights=[0.22, 0.18, 0.16, 0.22, 0.11, 0.11],
            k=1,
        )[0]

        sys_prompt = rng.choice(_SYSTEM_PROFILES)

        if bucket == "factual_short":
            topic, _ = rng.choice(_FACTUAL_TOPICS)
            variants = [
                f"What is the definition of {topic}? Keep it to two sentences.",
                f"Briefly explain {topic} in simple terms for a beginner.",
                f"Give me a quick TLDR of {topic} and one everyday example.",
                f"Translate 'Good morning, how are you?' to Spanish and define {topic}.",
            ]
            prompt = rng.choice(variants)
            difficulty = rng.uniform(0.05, 0.24)
            domain = "factual_qa"
            out_tokens = rng.randint(35, 95)

        elif bucket == "summary_long_easy":
            passage = rng.choice(_LONG_EASY_PASSAGES)
            # Repeat or enrich passage to create long-but-easy prompts (breaks naive length routers!)
            extra = rng.choice(_LONG_EASY_PASSAGES) if rng.random() < 0.55 else ""
            text_block = f"{passage}\n\n{extra}".strip()
            task = rng.choice([
                "Summarize the following notes into 3 concise bullet points:",
                "Fix any grammar typos and rewrite this update in a friendly tone:",
                "Extract all dates, numbers, and team names from this memo as JSON:",
                "Classify the overall sentiment (positive/neutral/negative) and give a 1-line TLDR:",
            ])
            prompt = f"{task}\n\n{text_block}"
            difficulty = rng.uniform(0.10, 0.30)
            domain = "summarization_format"
            out_tokens = rng.randint(55, 130)

        elif bucket == "classification_extract":
            snippets = [
                "Order #84921 arrived two days late and the box was dented.",
                "Love the new dark mode update—super fast on macOS!",
                "Please update our billing email from ops@acme.io to finance@acme.io by Friday.",
                "Invoice #3310 for $420.50 was paid via ACH transfer on March 4.",
                "The login button freezes on Safari 17 when cookies are blocked.",
            ]
            snippet = rng.choice(snippets)
            task = rng.choice([
                "Classify this ticket into [billing, bug, shipping, praise] and output JSON:",
                "Extract entity fields (id, date, sentiment) in CSV format:",
                "Rewrite this message politely for an external customer email:",
            ])
            prompt = f"{task}\n\"{snippet}\" (case #{i})"
            difficulty = rng.uniform(0.08, 0.28)
            domain = "classification_extract"
            out_tokens = rng.randint(30, 80)

        elif bucket == "medium_coding_sys":
            base = rng.choice(_MEDIUM_TASKS)
            modifier = rng.choice([
                " Include time and space complexity analysis.",
                " Provide clean, typed code and mention 2 key edge cases.",
                " Explain the core tradeoff clearly with a concrete example.",
                "",
            ])
            prompt = f"{base}{modifier}"
            difficulty = rng.uniform(0.42, 0.68)
            domain = "coding_systems"
            out_tokens = rng.randint(140, 260)

        elif bucket == "hard_short_proof":
            base = rng.choice(_SHORT_HARD_TASKS)
            suffix = rng.choice([
                " Show every step rigorously.",
                " Do not skip boundary cases.",
                "",
            ])
            prompt = f"{base}{suffix}"
            difficulty = rng.uniform(0.74, 0.96)
            domain = "math_proofs"
            out_tokens = rng.randint(180, 320)

        else:  # hard_long_design
            base = rng.choice(_LONG_HARD_TASKS)
            extra_req = rng.choice([
                "\nAlso compare failure modes under network partitions.",
                "\nInclude quantitative SLA bounds and verification strategy.",
                "",
            ])
            prompt = f"{base}{extra_req}"
            difficulty = rng.uniform(0.76, 0.98)
            domain = "systems_architecture"
            out_tokens = rng.randint(220, 380)

        # Calibrated probabilistic success curves per model tier:
        # Small (8B): strong on difficulty < 0.35, drops sharply above 0.50
        # Medium (32B): strong up to difficulty ~0.70, drops on hardest proofs/designs
        # Large (70B): strong across the board (~0.94-0.98)
        p_small = _sigmoid(11.0 * (0.40 - difficulty))
        p_medium = _sigmoid(10.0 * (0.71 - difficulty))
        p_large = _sigmoid(7.0 * (1.28 - difficulty))

        small_ok = 1 if rng.random() < p_small else 0
        # Monotonicity coupling: if small solved it, medium/large almost always solve it too
        medium_ok = 1 if (small_ok == 1 or rng.random() < p_medium) else 0
        large_ok = 1 if (medium_ok == 1 or rng.random() < p_large) else 0

        examples.append(
            RoutingExample(
                prompt=prompt,
                system_prompt=sys_prompt,
                domain=domain,
                difficulty=round(difficulty, 4),
                small_correct=small_ok,
                medium_correct=medium_ok,
                large_correct=large_ok,
                est_output_tokens=out_tokens,
            )
        )

    return examples


def load_jsonl_dataset(path: Path) -> list[RoutingExample]:
    """Load real recorded evaluation traces from JSONL for custom training."""
    examples: list[RoutingExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            examples.append(
                RoutingExample(
                    prompt=row["prompt"],
                    system_prompt=row.get("system_prompt", ""),
                    domain=row.get("domain", "custom"),
                    difficulty=float(row.get("difficulty", 0.5)),
                    small_correct=int(row["small_correct"]),
                    medium_correct=int(row["medium_correct"]),
                    large_correct=int(row.get("large_correct", 1)),
                    est_output_tokens=int(row.get("est_output_tokens", 128)),
                )
            )
    return examples
