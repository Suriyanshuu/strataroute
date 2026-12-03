/**
 * Progressive-enhancement controller for StrataRoute's live app-frame workbench.
 * Connects to FastAPI (/v1/route, /v1/chat/completions, /v1/simulate-burst, /v1/stats)
 * when running on the gateway server, and stays cleanly rendered if opened statically.
 */

const PRESETS = [
  {
    system: "You are a concise, accurate AI assistant.",
    prompt: "What is the capital of France? Answer in one sentence.",
  },
  {
    system: "You are a structured data extraction engine. Output valid JSON without extra commentary.",
    prompt:
      "Summarize the following notes into 3 concise bullet points:\n\nLast quarter, the retail analytics team migrated 14 regional dashboards from legacy CSV exports to automated daily reports. Store managers reported faster load times and fewer manual formatting errors across the Midwest and Northeast branches.",
  },
  {
    system: "You are a senior distributed systems engineer. Provide clear, verified technical answers.",
    prompt:
      "Implement a thread-safe LRU cache in Python with TTL expiration and O(1) get/put operations. Include time and space complexity analysis.",
  },
  {
    system: "You are an expert competitive programmer and formal mathematics tutor.",
    prompt: "Prove that there are infinitely many primes congruent to 3 mod 4. Show every step rigorously.",
  },
  {
    system: "You are a senior distributed systems engineer. Provide clear, verified technical answers.",
    prompt:
      "Design a multi-region, fault-tolerant distributed LLM inference serving architecture on Kubernetes addressing prefix-aware routing without hotspots, KEDA autoscaling on queue depth and p95 TTFT, and graceful spot GPU preemption handling.",
  },
  {
    system: "You are a structured data extraction engine. Output valid JSON without extra commentary.",
    prompt: 'Classify this ticket into [billing, bug, shipping, praise] and output JSON: "Invoice #3310 for $420.50 was paid via ACH transfer on March 4."',
  },
  {
    system: "You are a senior distributed systems engineer. Provide clear, verified technical answers.",
    prompt: "Write an SQL query using window functions to compute a 7-day rolling retention rate per signup cohort.",
  },
  {
    system: "You are an expert competitive programmer and formal mathematics tutor.",
    prompt: "Prove the FLP impossibility theorem intuition for asynchronous consensus with one faulty process.",
  },
  {
    system: "You are a helpful customer support agent for an enterprise cloud platform.",
    prompt: 'Rewrite this message politely for an external customer email: "Order #84921 arrived two days late and the box was dented."',
  },
];

const $ = (id) => document.getElementById(id);
let currentSystem = PRESETS[0].system;
let previewTimer = null;

async function previewRoute() {
  const promptEl = $("wb-prompt");
  const tauEl = $("wb-tau");
  const policyEl = $("wb-policy");
  if (!promptEl || !tauEl || !policyEl) return;

  const tau = Number(tauEl.value);
  $("wb-tau-val").textContent = tau.toFixed(2);
  $("wb-pin").style.left = `${tau * 100}%`;

  try {
    const res = await fetch("/v1/route", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: [
          { role: "system", content: currentSystem },
          { role: "user", content: promptEl.value.trim() || "Hello" },
        ],
        quality_threshold: tau,
        router_policy: policyEl.value,
      }),
    });
    if (!res.ok) return;
    const d = await res.json();

    $("wb-tier-badge").textContent = `${d.selected_tier.toUpperCase()} · ${d.model_id}`;
    $("wb-ps-val").textContent = `${(d.p_small_succeeds * 100).toFixed(1)}%`;
    $("wb-ps-bar").style.width = `${d.p_small_succeeds * 100}%`;
    $("wb-pm-val").textContent = `${(d.p_medium_succeeds * 100).toFixed(1)}%`;
    $("wb-pm-bar").style.width = `${d.p_medium_succeeds * 100}%`;
    $("wb-meta-line").innerHTML = [
      `<span>Replica: <b>${d.recommended_replica}</b></span>`,
      `<span>Prefix: <b>${d.prefix_hash}</b></span>`,
      `<span>Router: <b>${d.decision_latency_ms.toFixed(2)} ms</b></span>`,
    ].join("");
  } catch {
    // Static mode without FastAPI backend — keep pre-rendered values intact
  }
}

async function executeRoute() {
  const btn = $("wb-send-btn");
  btn.disabled = true;
  btn.textContent = "Routing...";
  try {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "auto",
        messages: [
          { role: "system", content: currentSystem },
          { role: "user", content: $("wb-prompt").value.trim() || "Hello" },
        ],
        quality_threshold: Number($("wb-tau").value),
        router_policy: $("wb-policy").value,
        enable_cascade: true,
        client_id: "web-workbench",
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const rt = data.routing;
    $("wb-tier-badge").textContent = `${rt.final_tier.toUpperCase()} · ${rt.model_id}`;
    $("wb-output").textContent = data.choices[0].message.content;
    const savedPct = rt.baseline_large_cost_usd > 0
      ? ((rt.cost_saved_usd / rt.baseline_large_cost_usd) * 100).toFixed(1)
      : "0.0";
    $("wb-meta-line").innerHTML = [
      `<span>Replica: <b>${rt.replica_id}</b></span>`,
      `<span>TTFT: <b>${rt.ttft_ms.toFixed(1)} ms</b></span>`,
      `<span>Saved: <b>${savedPct}%</b></span>`,
      rt.semantic_cache_hit ? `<span><b>Semantic hit</b></span>` : rt.kv_cache_hit ? `<span><b>KV hit</b></span>` : "",
      rt.escalated ? `<span><b>Cascaded (${rt.selected_tier} -> ${rt.final_tier})</b></span>` : "",
    ].join("");
    await syncStats();
  } catch (err) {
    $("wb-output").textContent = `Gateway unavailable (${err.message}). Start FastAPI with uvicorn to execute live requests.`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Send prompt";
  }
}

async function runLiveBurst() {
  const btn = $("wb-burst-btn");
  btn.disabled = true;
  btn.textContent = "Running 20-request burst...";
  try {
    const q = encodeURIComponent($("wb-tau").value);
    const p = encodeURIComponent($("wb-policy").value);
    const res = await fetch(`/v1/simulate-burst?n_requests=20&router_policy=${p}&quality_threshold=${q}`, {
      method: "POST",
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    updateStatsUI(data.stats);
  } catch {
    $("wb-live-stats").textContent = "Start FastAPI server to run live traffic bursts.";
  } finally {
    btn.disabled = false;
    btn.textContent = "Run 20-request live burst";
  }
}

function updateStatsUI(stats) {
  if (!stats?.telemetry) return;
  const tel = stats.telemetry;
  const td = tel.tier_distribution || {};
  $("wb-provider-badge").textContent = stats.provider || "simulator";
  if (tel.total_requests > 0) {
    $("wb-cnt-all").textContent = String(tel.total_requests);
    $("wb-cnt-small").textContent = String(td.small || 0);
    $("wb-cnt-med").textContent = String(td.medium || 0);
    $("wb-cnt-large").textContent = String(td.large || 0);
    $("wb-live-stats").textContent =
      `${tel.total_requests} reqs · ${tel.cost_savings_pct.toFixed(1)}% saved · p95 TTFT ${tel.ttft_p95_ms.toFixed(1)} ms`;
  }
}

async function syncStats() {
  try {
    const res = await fetch("/v1/stats");
    if (res.ok) updateStatsUI(await res.json());
  } catch {
    // Offline static check mode
  }
}

function init() {
  const rows = document.querySelectorAll("#wb-preset-rows .ui-win__row");
  rows.forEach((row) => {
    const pick = () => {
      const idx = Number(row.dataset.preset);
      const item = PRESETS[idx];
      if (!item) return;
      rows.forEach((r) => r.classList.remove("is-selected"));
      row.classList.add("is-selected");
      currentSystem = item.system;
      $("wb-prompt").value = item.prompt;
      previewRoute();
    };
    row.addEventListener("click", pick);
    row.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        pick();
      }
    });
  });

  $("wb-prompt")?.addEventListener("input", () => {
    clearTimeout(previewTimer);
    previewTimer = setTimeout(previewRoute, 140);
  });
  $("wb-tau")?.addEventListener("input", () => {
    clearTimeout(previewTimer);
    previewTimer = setTimeout(previewRoute, 40);
  });
  $("wb-policy")?.addEventListener("change", previewRoute);
  $("wb-send-btn")?.addEventListener("click", executeRoute);
  $("wb-burst-btn")?.addEventListener("click", runLiveBurst);
}

init();
