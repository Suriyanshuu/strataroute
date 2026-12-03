"""Real-world MMLU + GSM8K evaluation harness for $0 free-tier cloud LLMs (Groq / Gemini / OpenRouter).

Fetches public GSM8K (grade-school math) and MMLU (STEM & CS multiple-choice) questions via
Hugging Face's lightweight Datasets Server REST API (with a curated built-in fallback slice),
evaluates Small vs. Medium vs. Large model tiers, grades exact answers, and writes a JSONL
ground-truth trace ready for `uv run python -m strataroute.ml.train --dataset ...`.

Usage:
  # With $0 free Groq API key (console.groq.com):
  export GROQ_API_KEY="gsk_..."
  uv run python benchmarks/eval_real_llms.py --provider groq --limit 60

  # With $0 free Google Gemini API key (aistudio.google.com):
  export GEMINI_API_KEY="AIza..."
  uv run python benchmarks/eval_real_llms.py --provider gemini --limit 60

  # Offline dry-run smoke test (no API key needed):
  uv run python benchmarks/eval_real_llms.py --provider simulator --limit 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console
from rich.table import Table

from strataroute.config import ModelTier, Settings, estimate_cost_usd
from strataroute.providers.base import BaseLLMProvider
from strataroute.providers.cloud import GeminiProvider, GroqProvider, OpenRouterProvider
from strataroute.providers.simulator import CalibratedSimulatorProvider
from strataroute.schemas import ChatMessage

console = Console()

_GSM8K_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_MMLU_LETTER_RE = re.compile(r"\b([A-D])\b")


@dataclass(frozen=True)
class EvalItem:
    benchmark: str  # "gsm8k" | "mmlu"
    domain: str
    prompt: str
    expected_answer: str  # canonical number string or option letter A/B/C/D


# Curated real-style GSM8K & MMLU questions for offline / CI smoke runs
_FALLBACK_ITEMS: list[EvalItem] = [
    EvalItem(
        benchmark="mmlu",
        domain="computer_science",
        prompt=(
            "Answer with only the single option letter (A, B, C, or D).\n"
            "Question: What is the worst-case time complexity of inserting an element into a binary min-heap of size n?\n"
            "A. O(1)\nB. O(log n)\nC. O(n)\nD. O(n log n)"
        ),
        expected_answer="B",
    ),
    EvalItem(
        benchmark="mmlu",
        domain="computer_science",
        prompt=(
            "Answer with only the single option letter (A, B, C, or D).\n"
            "Question: Which scheduling anomaly can occur under FIFO page replacement when increasing the number of page frames?\n"
            "A. Thrashing\nB. Priority inversion\nC. Belady's anomaly\nD. Convoy effect"
        ),
        expected_answer="C",
    ),
    EvalItem(
        benchmark="mmlu",
        domain="machine_learning",
        prompt=(
            "Answer with only the single option letter (A, B, C, or D).\n"
            "Question: In L2-regularized linear regression (Ridge), increasing the regularization weight lambda generally:\n"
            "A. Decreases bias and increases variance\n"
            "B. Increases bias and decreases variance\n"
            "C. Increases both bias and variance\n"
            "D. Leaves both bias and variance unchanged"
        ),
        expected_answer="B",
    ),
    EvalItem(
        benchmark="mmlu",
        domain="distributed_systems",
        prompt=(
            "Answer with only the single option letter (A, B, C, or D).\n"
            "Question: According to the CAP theorem, during a network partition a distributed data store must trade off between:\n"
            "A. Latency and throughput\nB. Durability and atomicity\nC. Consistency and availability\nD. Sharding and replication"
        ),
        expected_answer="C",
    ),
    EvalItem(
        benchmark="gsm8k",
        domain="math_reasoning",
        prompt=(
            "Solve the math problem step-by-step and end with 'Final Answer: <number>'.\n"
            "A cloud cluster processes 45 requests per second on each of its 4 small GPU nodes. "
            "If traffic increases by 20% and 1 node goes offline, how many requests per second must each remaining node handle?"
        ),
        expected_answer="72",
    ),
    EvalItem(
        benchmark="gsm8k",
        domain="math_reasoning",
        prompt=(
            "Solve the math problem step-by-step and end with 'Final Answer: <number>'.\n"
            "A bookstore sells 18 hardcover books at $24 each and 25 paperbacks at $12 each. "
            "If shipping costs $42 total, what is the net revenue in dollars?"
        ),
        expected_answer="690",
    ),
    EvalItem(
        benchmark="gsm8k",
        domain="math_reasoning",
        prompt=(
            "Solve the math problem step-by-step and end with 'Final Answer: <number>'.\n"
            "A train travels 180 miles at 60 mph, then 120 miles at 40 mph. What is the total travel time in hours?"
        ),
        expected_answer="6",
    ),
    EvalItem(
        benchmark="gsm8k",
        domain="math_reasoning",
        prompt=(
            "Solve the math problem step-by-step and end with 'Final Answer: <number>'.\n"
            "Maria has 3 times as many notebooks as Leo. Together they have 48 notebooks. How many notebooks does Maria have?"
        ),
        expected_answer="36",
    ),
]


def extract_gsm8k_answer(text: str) -> str:
    """Extract the final numerical answer from a GSM8K response or ground-truth solution."""
    if "####" in text:
        tail = text.split("####")[-1]
    elif "Final Answer:" in text:
        tail = text.split("Final Answer:")[-1]
    else:
        tail = text
    nums = _GSM8K_NUM_RE.findall(tail)
    if not nums:
        return ""
    raw = nums[-1].replace(",", "")
    try:
        val = float(raw)
        return str(int(val)) if val.is_integer() else f"{val:.4f}".rstrip("0").rstrip(".")
    except ValueError:
        return raw


def extract_mmlu_choice(text: str) -> str:
    """Extract single option letter A/B/C/D from a model's response."""
    clean = text.strip().upper()
    if clean in {"A", "B", "C", "D"}:
        return clean
    matches = _MMLU_LETTER_RE.findall(clean)
    return matches[0] if matches else ""


def grade_response(item: EvalItem, response_text: str) -> int:
    if item.benchmark == "gsm8k":
        return 1 if extract_gsm8k_answer(response_text) == item.expected_answer else 0
    return 1 if extract_mmlu_choice(response_text) == item.expected_answer else 0


async def fetch_public_items(limit: int, use_remote: bool = True) -> list[EvalItem]:
    """Fetch balanced GSM8K + MMLU slices from Hugging Face Datasets Server, with offline fallback."""
    if not use_remote:
        return (_FALLBACK_ITEMS * ((limit // len(_FALLBACK_ITEMS)) + 1))[:limit]

    half = max(1, limit // 2)
    items: list[EvalItem] = []

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            # 1. GSM8K test split
            gsm_resp = await client.get(
                "https://datasets-server.huggingface.co/rows",
                params={
                    "dataset": "openai/gsm8k",
                    "config": "main",
                    "split": "test",
                    "offset": 0,
                    "length": min(100, half),
                },
            )
            gsm_resp.raise_for_status()
            for row_wrap in gsm_resp.json().get("rows", []):
                row = row_wrap["row"]
                ans = extract_gsm8k_answer(row["answer"])
                items.append(
                    EvalItem(
                        benchmark="gsm8k",
                        domain="math_reasoning",
                        prompt=(
                            "Solve the math problem step-by-step and end with 'Final Answer: <number>'.\n"
                            f"{row['question']}"
                        ),
                        expected_answer=ans,
                    )
                )

            # 2. MMLU college_computer_science + high_school_mathematics
            mmlu_resp = await client.get(
                "https://datasets-server.huggingface.co/rows",
                params={
                    "dataset": "cais/mmlu",
                    "config": "college_computer_science",
                    "split": "test",
                    "offset": 0,
                    "length": min(100, limit - len(items)),
                },
            )
            mmlu_resp.raise_for_status()
            letters = ["A", "B", "C", "D"]
            for row_wrap in mmlu_resp.json().get("rows", []):
                row = row_wrap["row"]
                choices = row["choices"]
                formatted = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(min(4, len(choices))))
                items.append(
                    EvalItem(
                        benchmark="mmlu",
                        domain="computer_science",
                        prompt=(
                            "Answer with only the single option letter (A, B, C, or D).\n"
                            f"Question: {row['question']}\n{formatted}"
                        ),
                        expected_answer=letters[int(row["answer"])],
                    )
                )
    except Exception as exc:
        console.print(f"[yellow]Remote HF dataset fetch unavailable ({exc}); using curated offline MMLU/GSM8K slice.[/yellow]")
        return (_FALLBACK_ITEMS * ((limit // len(_FALLBACK_ITEMS)) + 1))[:limit]

    return items[:limit] if items else _FALLBACK_ITEMS[:limit]


def build_provider(name: str) -> BaseLLMProvider:
    if name == "groq":
        key = os.environ.get("GROQ_API_KEY", "")
        if not key:
            raise SystemExit("GROQ_API_KEY is not set. Get a free key at https://console.groq.com")
        return GroqProvider(api_key=key)
    if name == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "")
        if not key:
            raise SystemExit("GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com")
        return GeminiProvider(api_key=key)
    if name == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise SystemExit("OPENROUTER_API_KEY is not set. Get a free key at https://openrouter.ai")
        return OpenRouterProvider(api_key=key)
    return CalibratedSimulatorProvider(sleep_scale=0.0)


async def run_evaluation(
    provider_name: str,
    limit: int,
    output_jsonl: Path,
    offline: bool,
    delay_seconds: float,
) -> dict[str, Any]:
    settings = Settings()
    tiers = settings.build_tier_registry()
    provider = build_provider(provider_name)
    items = await fetch_public_items(limit=limit, use_remote=not offline)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    tier_correct = {ModelTier.SMALL: 0, ModelTier.MEDIUM: 0, ModelTier.LARGE: 0}
    tier_cost = {ModelTier.SMALL: 0.0, ModelTier.MEDIUM: 0.0, ModelTier.LARGE: 0.0}
    tier_latency = {ModelTier.SMALL: 0.0, ModelTier.MEDIUM: 0.0, ModelTier.LARGE: 0.0}

    sys_msg = "You are a precise problem solver. Follow output formatting instructions strictly."

    for idx, item in enumerate(items, start=1):
        msgs = [ChatMessage(role="system", content=sys_msg), ChatMessage(role="user", content=item.prompt)]
        outcomes: dict[ModelTier, int] = {}
        out_tokens = 128

        for tier in (ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE):
            spec = tiers[tier]
            res = await provider.complete(msgs, spec, max_tokens=256, temperature=0.0)
            ok = grade_response(item, res.content)
            outcomes[tier] = ok
            tier_correct[tier] += ok
            tier_cost[tier] += estimate_cost_usd(spec, res.prompt_tokens, res.completion_tokens)
            tier_latency[tier] += res.total_latency_ms
            out_tokens = res.completion_tokens
            if delay_seconds > 0 and provider_name != "simulator":
                await asyncio.sleep(delay_seconds)

        records.append(
            {
                "id": idx,
                "benchmark": item.benchmark,
                "domain": item.domain,
                "system_prompt": sys_msg,
                "prompt": item.prompt,
                "expected_answer": item.expected_answer,
                "small_correct": outcomes[ModelTier.SMALL],
                "medium_correct": outcomes[ModelTier.MEDIUM],
                "large_correct": outcomes[ModelTier.LARGE],
                "est_output_tokens": out_tokens,
            }
        )

    with output_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    n = max(1, len(records))
    summary = {
        "provider": provider_name,
        "n_evaluated": len(records),
        "output_jsonl": str(output_jsonl),
        "tiers": {
            t.value: {
                "accuracy": round(tier_correct[t] / n, 4),
                "total_cost_usd": round(tier_cost[t], 6),
                "avg_latency_ms": round(tier_latency[t] / n, 2),
            }
            for t in (ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE)
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate real free-tier LLMs on MMLU + GSM8K.")
    parser.add_argument("--provider", choices=["groq", "gemini", "openrouter", "simulator"], default="simulator")
    parser.add_argument("--limit", type=int, default=20, help="Total prompts to evaluate (split GSM8K/MMLU).")
    parser.add_argument("--output", type=Path, default=Path("artifacts/real_llm_eval_trace.jsonl"))
    parser.add_argument("--offline", action="store_true", help="Use curated offline MMLU/GSM8K slice without HF network call.")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay (seconds) between API calls to respect free-tier RPM.")
    args = parser.parse_args()

    summary = asyncio.run(
        run_evaluation(
            provider_name=args.provider,
            limit=args.limit,
            output_jsonl=args.output,
            offline=args.offline,
            delay_seconds=args.delay,
        )
    )

    table = Table(title=f"MMLU + GSM8K Multi-Tier Evaluation ({summary['provider']}, n={summary['n_evaluated']})")
    table.add_column("Tier", style="cyan")
    table.add_column("Accuracy", justify="right")
    table.add_column("Avg Latency (ms)", justify="right")
    table.add_column("Est. Cost (USD)", justify="right")

    for tier_name, m in summary["tiers"].items():
        table.add_row(
            tier_name.upper(),
            f"{m['accuracy'] * 100:.1f}%",
            f"{m['avg_latency_ms']:.1f}",
            f"${m['total_cost_usd']:.6f}",
        )
    console.print(table)
    console.print(f"[green]Trace saved to {summary['output_jsonl']}[/green]")
    console.print(
        f"Retrain router on this trace: [bold]uv run python -m strataroute.ml.train --dataset {summary['output_jsonl']}[/bold]"
    )


if __name__ == "__main__":
    main()
