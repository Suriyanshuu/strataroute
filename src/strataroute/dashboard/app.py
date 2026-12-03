"""Interactive StrataRoute Ops & Routing Playground Dashboard (Streamlit)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from strataroute.config import RouterPolicyType, Settings
from strataroute.gateway.orchestrator import GatewayOrchestrator
from strataroute.schemas import ChatCompletionRequest, ChatMessage

st.set_page_config(
    page_title="StrataRoute — Offline Evaluation Notebook",
    layout="wide",
)


@st.cache_resource
def get_orchestrator() -> GatewayOrchestrator:
    return GatewayOrchestrator(settings=Settings(), sleep_scale=0.02)


orch = get_orchestrator()

st.title("StrataRoute — Offline Evaluation Notebook")
st.caption(
    "Offline research & benchmark explorer. For the canonical live workbench, run the FastAPI "
    "gateway (`uvicorn strataroute.gateway.app:app --port 8088`)."
)

tab_play, tab_telemetry, tab_bench = st.tabs(
    ["Routing Playground", "Live Gateway Telemetry", "Reproducible Benchmarks"]
)

PRESETS = {
    "Short Easy (Factual)": "What is the capital of France? Answer in one sentence.",
    "Long Easy (Summarization Trap for Length Routers)": (
        "Summarize the following notes into 3 concise bullet points:\n\n"
        "Last quarter, the retail analytics team migrated 14 regional dashboards from legacy CSV "
        "exports to automated daily reports. Store managers reported faster load times and fewer "
        "manual formatting errors across the Midwest and Northeast branches. Customer satisfaction "
        "scores improved slightly from 4.2 to 4.4 out of 5.0 while support ticket volume dropped by "
        "12 percent during the holiday rush."
    ),
    "Medium (Coding & Systems)": (
        "Implement a thread-safe LRU cache in Python with TTL expiration and O(1) get/put operations. "
        "Include time and space complexity analysis."
    ),
    "Short Hard (Proof Trap for Length Routers)": (
        "Prove that there are infinitely many primes congruent to 3 mod 4. Show every step rigorously."
    ),
    "Long Hard (Distributed Systems Design)": (
        "Design a multi-region, fault-tolerant distributed LLM inference serving architecture on "
        "Kubernetes. Address prefix-aware routing without hotspots, KEDA autoscaling on queue depth "
        "and p95 TTFT, spot GPU preemption handling, and formal tail-latency tradeoffs."
    ),
}

with tab_play:
    col_left, col_right = st.columns([1.3, 1.0])
    with col_left:
        preset = st.selectbox("Choose a benchmark prompt preset", list(PRESETS.keys()))
        system_prompt = st.text_input(
            "System Prompt (drives Prefix-Aware KV-Cache hash ring)",
            value="You are a concise, accurate AI assistant.",
        )
        user_prompt = st.text_area("User Prompt", value=PRESETS[preset], height=160)

        c1, c2, c3 = st.columns(3)
        policy = c1.selectbox(
            "Router Policy",
            [p.value for p in RouterPolicyType],
            index=3,
        )
        q_thresh = c2.slider("Quality Threshold (P_small)", 0.10, 0.98, 0.72, 0.02)
        enable_cascade = c3.checkbox("Enable Confidence Cascade", value=True)
        bypass_cache = st.checkbox("Bypass Semantic Cache", value=False)

        run_btn = st.button("Send Request Through Gateway", type="primary", use_container_width=True)

    with col_right:
        if run_btn and user_prompt.strip():
            req = ChatCompletionRequest(
                model="auto",
                messages=[
                    ChatMessage(role="system", content=system_prompt),
                    ChatMessage(role="user", content=user_prompt),
                ],
                router_policy=policy,
                quality_threshold=q_thresh,
                enable_cascade=enable_cascade,
                bypass_cache=bypass_cache,
            )
            resp = asyncio.run(orch.complete(req))
            rt = resp.routing

            m1, m2, m3 = st.columns(3)
            m1.metric("Final Tier", rt.final_tier.value.upper(), delta=f"Init: {rt.selected_tier.value}")
            m2.metric("TTFT (ms)", f"{rt.ttft_ms:.1f}", delta="KV Hit" if rt.kv_cache_hit else "KV Miss")
            m3.metric("Cost Saved", f"${rt.cost_saved_usd * 1000:.3f}m", delta="Sem Cache" if rt.semantic_cache_hit else rt.replica_id)

            st.markdown("**Calibrated Router Probabilities**")
            st.progress(min(1.0, max(0.0, rt.p_small_succeeds)), text=f"P(Small Tier Succeeds) = {rt.p_small_succeeds:.2%}")
            st.progress(min(1.0, max(0.0, rt.p_medium_succeeds)), text=f"P(Medium Tier Succeeds) = {rt.p_medium_succeeds:.2%}")

            if rt.escalated:
                st.warning(f"Confidence Cascade Triggered: {rt.selected_tier.value} -> {rt.final_tier.value} ({rt.escalation_reason})")

            st.markdown("**Model Response**")
            st.info(resp.choices[0].message.content)

            with st.expander("Full Routing Metadata JSON"):
                st.json(rt.model_dump())
        else:
            st.info("Select a preset or type any prompt and click **Send Request Through Gateway**.")

with tab_telemetry:
    stats = orch.system_stats()
    tel = stats["telemetry"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Requests", tel["total_requests"])
    k2.metric("Cost Savings vs Always-Large", f"{tel['cost_savings_pct']:.1f}%")
    k3.metric("p95 TTFT (ms)", f"{tel['ttft_p95_ms']:.1f}")
    k4.metric("Semantic / KV Hit Rate", f"{tel['semantic_cache_hit_rate']*100:.0f}% / {tel['kv_cache_hit_rate']*100:.0f}%")

    if tel["recent_events"]:
        st.subheader("Recent Routed Requests")
        st.dataframe(pd.DataFrame(tel["recent_events"]), use_container_width=True)
    else:
        st.caption("Send requests in the Routing Playground tab to populate live telemetry.")

with tab_bench:
    results_dir = Path("benchmarks/results")
    summary_path = results_dir / "benchmark_summary.json"
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        st.subheader("1. Cost vs. Accuracy Pareto Frontier")
        if (results_dir / "pareto_frontier.png").exists():
            st.image(str(results_dir / "pareto_frontier.png"), use_container_width=True)

        st.subheader("2. Prefix-Aware Bounded-Load KV-Cache Ablation")
        if (results_dir / "kv_cache_ablation.png").exists():
            st.image(str(results_dir / "kv_cache_ablation.png"), use_container_width=True)

        st.subheader("3. End-to-End Bursty Traffic Load Test")
        if (results_dir / "burst_latency_breakdown.png").exists():
            st.image(str(results_dir / "burst_latency_breakdown.png"), use_container_width=True)

        with st.expander("Raw Benchmark Summary JSON"):
            st.json(data)
    else:
        st.warning("Run `uv run python benchmarks/run_benchmarks.py` to generate benchmark results.")
