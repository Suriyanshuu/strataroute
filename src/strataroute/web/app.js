const PRESETS = [
  {
    id: "short-easy",
    label: "Short easy (Factual)",
    system: "You are a concise, accurate AI assistant.",
    prompt: "What is the capital of France? Answer in one sentence.",
  },
  {
    id: "long-easy",
    label: "Long easy (Length trap)",
    system: "You are a structured data extraction engine. Output valid JSON without extra commentary.",
    prompt:
      "Summarize the following quarterly memo into 3 concise bullet points and classify the overall sentiment:\n\n" +
      "Last quarter, the retail analytics team migrated 14 regional dashboards from legacy CSV exports to automated daily reports. Store managers reported faster load times and fewer manual formatting errors across the Midwest and Northeast branches. Customer satisfaction scores improved from 4.2 to 4.4 out of 5.0 while support ticket volume dropped by 12 percent during the holiday rush.",
  },
  {
    id: "medium-code",
    label: "Medium (Coding & systems)",
    system: "You are a senior distributed systems engineer. Provide clear, verified technical answers.",
    prompt:
      "Implement a thread-safe LRU cache in Python with TTL expiration and O(1) get/put operations. Include time and space complexity analysis.",
  },
  {
    id: "short-hard",
    label: "Short hard (Proof trap)",
    system: "You are an expert competitive programmer and formal mathematics tutor.",
    prompt: "Prove that there are infinitely many primes congruent to 3 mod 4. Show every step rigorously.",
  },
  {
    id: "long-hard",
    label: "Long hard (K8s architecture)",
    system: "You are a senior distributed systems engineer. Provide clear, verified technical answers.",
    prompt:
      "Design a multi-region, fault-tolerant distributed LLM inference serving architecture on Kubernetes.\n" +
      "1. Prefix-aware routing to maximize vLLM KV-cache reuse without creating hotspot replicas.\n" +
      "2. Custom KEDA autoscaling on queue depth and p95 TTFT instead of CPU utilization.\n" +
      "3. Graceful spot GPU preemption handling with zero dropped SSE connections.",
  },
];

const $ = (id) => document.getElementById(id);

let previewTimer = null;
let benchmarksLoaded = false;

function showToast(message) {
  const el = $("toast");
  el.textContent = message;
  el.classList.remove("is-hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("is-hidden"), 2800);
}

function tierClass(tier) {
  if (tier === "small") return "tier-small";
  if (tier === "medium") return "tier-medium";
  return "tier-large";
}

function initTabs() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".nav-tab").forEach((b) => {
        b.classList.toggle("is-active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("is-active", panel.id === `panel-${target}`);
      });
      if (target === "benchmarks" && !benchmarksLoaded) {
        loadBenchmarks();
      }
      if (target === "topology") {
        refreshStats();
      }
    });
  });
}

function initPresets() {
  const bar = $("preset-bar");
  PRESETS.forEach((p, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-chip" + (idx === 0 ? " is-selected" : "");
    btn.textContent = p.label;
    btn.addEventListener("click", () => {
      document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("is-selected"));
      btn.classList.add("is-selected");
      $("system-prompt").value = p.system;
      $("user-prompt").value = p.prompt;
      schedulePreview(0);
    });
    bar.appendChild(btn);
  });

  $("system-prompt").value = PRESETS[0].system;
  $("user-prompt").value = PRESETS[0].prompt;
}

function getMessages() {
  const msgs = [];
  const sys = $("system-prompt").value.trim();
  const usr = $("user-prompt").value.trim();
  if (sys) msgs.push({ role: "system", content: sys });
  msgs.push({ role: "user", content: usr || "Hello" });
  return msgs;
}

function schedulePreview(delay = 140) {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(updateRoutePreview, delay);
}

async function updateRoutePreview() {
  const threshold = Number($("threshold-slider").value);
  $("threshold-value").textContent = threshold.toFixed(2);
  $("pin-small").style.left = `${threshold * 100}%`;

  const payload = {
    messages: getMessages(),
    quality_threshold: threshold,
    router_policy: $("policy-select").value,
  };

  try {
    const res = await fetch("/v1/route", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) return;
    const data = await res.json();

    const pill = $("preview-tier-pill");
    pill.textContent = data.selected_tier.toUpperCase();
    pill.className = `tier-pill ${tierClass(data.selected_tier)}`;

    $("preview-model").textContent = data.model_id;
    $("preview-latency").textContent = `${data.decision_latency_ms.toFixed(2)} ms`;
    $("preview-hash").textContent = data.prefix_hash;
    $("preview-replica").textContent = data.recommended_replica;

    const pSmall = Math.max(0, Math.min(1, data.p_small_succeeds));
    const pMed = Math.max(0, Math.min(1, data.p_medium_succeeds));
    const comp = Math.max(0, Math.min(1, data.complexity_score));

    $("prob-small-val").textContent = `${(pSmall * 100).toFixed(1)}%`;
    $("prob-small-bar").style.width = `${pSmall * 100}%`;
    $("prob-medium-val").textContent = `${(pMed * 100).toFixed(1)}%`;
    $("prob-medium-bar").style.width = `${pMed * 100}%`;
    $("complexity-val").textContent = comp.toFixed(2);
    $("complexity-bar").style.width = `${comp * 100}%`;

    const f = data.extracted_features || {};
    const chips = [
      ["tokens", Math.round(Math.expm1(f.est_tokens_log || 0))],
      ["reasoning cues", Math.round(f.reasoning_cue_count || 0)],
      ["simple cues", Math.round(f.simple_cue_count || 0)],
      ["math density", (f.math_density || 0).toFixed(2)],
      ["code density", (f.code_syntax_density || 0).toFixed(2)],
      ["multi-part", Math.round(f.multipart_item_count || 0)],
    ];
    $("feature-chips").innerHTML = chips
      .map(([k, v]) => `<span class="feat-chip">${k}: <strong>${v}</strong></span>`)
      .join("");
  } catch (err) {
    console.error("Route preview failed:", err);
  }
}

async function sendCompletion() {
  const btn = $("send-btn");
  btn.disabled = true;
  btn.textContent = "Routing…";
  $("cascade-callout").classList.add("is-hidden");

  const stream = $("stream-toggle").checked;
  const payload = {
    model: "auto",
    messages: getMessages(),
    stream,
    quality_threshold: Number($("threshold-slider").value),
    router_policy: $("policy-select").value,
    enable_cascade: $("cascade-toggle").checked,
    bypass_cache: $("bypass-cache-toggle").checked,
    client_id: "web-console",
  };

  try {
    if (stream) {
      await handleStreamingCompletion(payload);
    } else {
      const res = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Request failed");
      }
      const data = await res.json();
      const rt = data.routing;
      $("response-body").textContent = data.choices[0].message.content;

      const badges = [
        `<span class="badge ${rt.final_tier === "small" ? "badge-teal" : rt.final_tier === "medium" ? "badge-cobalt" : "badge-amber"}">${rt.final_tier.toUpperCase()} · ${rt.model_id}</span>`,
        `<span class="badge badge-muted">TTFT ${rt.ttft_ms.toFixed(1)} ms</span>`,
        `<span class="badge badge-muted">${rt.replica_id}</span>`,
      ];
      if (rt.semantic_cache_hit) {
        badges.push(`<span class="badge badge-teal">Semantic hit (${(rt.semantic_similarity * 100).toFixed(0)}%)</span>`);
      } else if (rt.kv_cache_hit) {
        badges.push(`<span class="badge badge-cobalt">KV prefix hit</span>`);
      }
      if (rt.cost_saved_usd > 0) {
        badges.push(`<span class="badge badge-teal">Saved $${(rt.cost_saved_usd * 1000).toFixed(3)}m</span>`);
      }
      $("response-badges").innerHTML = badges.join("");

      if (rt.escalated) {
        $("cascade-callout").classList.remove("is-hidden");
        $("cascade-detail").textContent = `${rt.selected_tier.toUpperCase()} -> ${rt.final_tier.toUpperCase()} (${rt.escalation_reason})`;
      }
    }
    await refreshStats();
  } catch (err) {
    $("response-body").textContent = `Error: ${err.message}`;
    $("response-badges").innerHTML = `<span class="badge badge-amber">Request failed</span>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Route & run";
  }
}

async function handleStreamingCompletion(payload) {
  $("response-body").textContent = "";
  $("response-badges").innerHTML = `<span class="badge badge-cobalt">Streaming SSE…</span>`;

  const res = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok || !res.body) {
    throw new Error(`Stream error (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n\n");
    buffer = lines.pop() || "";

    for (const chunk of lines) {
      const line = chunk.trim();
      if (!line.startsWith("data: ")) continue;
      const body = line.slice(6).trim();
      if (body === "[DONE]") continue;
      const evt = JSON.parse(body);
      if (evt.strataroute) {
        const sr = evt.strataroute;
        $("response-badges").innerHTML = [
          `<span class="badge ${sr.tier === "small" ? "badge-teal" : sr.tier === "medium" ? "badge-cobalt" : "badge-amber"}">SSE · ${sr.tier.toUpperCase()}</span>`,
          `<span class="badge badge-muted">${sr.replica_id}</span>`,
          sr.kv_cache_hit ? `<span class="badge badge-cobalt">KV prefix hit</span>` : "",
        ].join("");
      }
      const delta = evt.choices?.[0]?.delta?.content;
      if (delta) {
        $("response-body").textContent += delta;
      }
    }
  }
}

async function runBurst() {
  const btn = $("burst-btn");
  btn.disabled = true;
  btn.textContent = "Running burst…";
  try {
    const q = encodeURIComponent($("threshold-slider").value);
    const p = encodeURIComponent($("policy-select").value);
    const res = await fetch(`/v1/simulate-burst?n_requests=20&router_policy=${p}&quality_threshold=${q}`, {
      method: "POST",
    });
    if (!res.ok) throw new Error("Burst failed");
    const data = await res.json();
    renderStats(data.stats);
    showToast(
      `Burst complete: ${data.completed} reqs · ${data.semantic_hits} semantic hits · ${data.kv_hits} KV hits`
    );
  } catch (err) {
    showToast(`Burst error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run 20-req burst";
  }
}

async function refreshStats() {
  try {
    const res = await fetch("/v1/stats");
    if (!res.ok) return;
    const stats = await res.json();
    renderStats(stats);
  } catch (err) {
    console.error("Stats fetch failed:", err);
  }
}

function renderStats(stats) {
  $("provider-label").textContent = `${stats.provider} · ${stats.default_policy}`;

  const tel = stats.telemetry;
  $("kpi-requests").textContent = tel.total_requests.toLocaleString();
  const td = tel.tier_distribution || { small: 0, medium: 0, large: 0 };
  $("kpi-tier-split").textContent = `Small ${td.small || 0} · Med ${td.medium || 0} · Large ${td.large || 0}`;

  $("kpi-savings").textContent = `${tel.cost_savings_pct.toFixed(1)}%`;
  $("kpi-dollars").textContent = `$${tel.cost_saved_usd.toFixed(4)} saved vs. $${tel.baseline_large_cost_usd.toFixed(4)}`;

  $("kpi-ttft").textContent = `${tel.ttft_p95_ms.toFixed(1)} ms`;
  $("kpi-e2e").textContent = `p50 TTFT ${tel.ttft_p50_ms.toFixed(1)} ms · p95 E2E ${tel.e2e_p95_ms.toFixed(1)} ms`;

  $("kpi-cache").textContent = `${(tel.semantic_cache_hit_rate * 100).toFixed(0)}% / ${(tel.kv_cache_hit_rate * 100).toFixed(0)}%`;
  $("kpi-escalations").textContent = `Semantic / KV hit · ${(tel.escalation_rate * 100).toFixed(1)}% cascades`;

  renderLedger(tel.recent_events || []);
  renderTopology(stats);
}

function renderLedger(events) {
  $("ledger-count").textContent = `${events.length} recent events`;
  const tbody = $("ledger-body");
  if (!events.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="empty-row">No requests routed yet. Send a prompt or click "Run 20-req burst" to populate live telemetry.</td></tr>`;
    return;
  }

  tbody.innerHTML = events
    .slice(0, 20)
    .map((e) => {
      const routeText = e.escalated
        ? `<span class="tier-pill ${tierClass(e.selected_tier)}">${e.selected_tier}</span> &rarr; <span class="tier-pill ${tierClass(e.final_tier)}">${e.final_tier}</span>`
        : `<span class="tier-pill ${tierClass(e.final_tier)}">${e.final_tier}</span>`;
      const signals = [];
      if (e.semantic_hit) signals.push(`<span class="badge badge-teal">Sem cache</span>`);
      if (e.kv_hit) signals.push(`<span class="badge badge-cobalt">KV hit</span>`);
      if (e.escalated) signals.push(`<span class="badge badge-amber">Cascaded</span>`);
      if (!signals.length) signals.push(`<span class="badge badge-muted">Fresh</span>`);

      return `<tr>
        <td class="mono">${e.policy}</td>
        <td>${routeText}</td>
        <td class="mono">${e.model_id}</td>
        <td class="mono">${e.replica_id}</td>
        <td class="num mono">${(e.p_small * 100).toFixed(0)}%</td>
        <td class="num mono">${e.ttft_ms.toFixed(1)} ms</td>
        <td class="num mono">${e.e2e_ms.toFixed(1)} ms</td>
        <td class="num mono">$${(e.cost_usd * 1000).toFixed(3)}m</td>
        <td>${signals.join(" ")}</td>
      </tr>`;
    })
    .join("");
}

function renderTopology(stats) {
  const ringsEl = $("rings-grid");
  const tiers = [
    { key: "small", label: "Small (8B)", color: "#0d9488" },
    { key: "medium", label: "Medium (32B)", color: "#2563eb" },
    { key: "large", label: "Large (70B)", color: "#b45309" },
  ];

  ringsEl.innerHTML = tiers
    .map(({ key, label, color }) => {
      const ring = stats.prefix_rings[key];
      const replicas = Object.entries(ring.active_load_per_replica || {});
      const nodesSvg = replicas
        .map(([rid, load], idx) => {
          const angle = (idx / Math.max(1, replicas.length)) * Math.PI * 2 - Math.PI / 2;
          const cx = 80 + Math.cos(angle) * 52;
          const cy = 80 + Math.sin(angle) * 52;
          return `
            <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="15" fill="#ffffff" stroke="${color}" stroke-width="2.5" />
            <text x="${cx.toFixed(1)}" y="${(cy + 4).toFixed(1)}" text-anchor="middle" font-size="10" font-family="JetBrains Mono" font-weight="600" fill="#111827">${rid.slice(-1)}:${load}</text>
          `;
        })
        .join("");

      return `<div class="ring-card">
        <div class="ring-card-head">
          <strong>${label}</strong>
          <span class="tier-pill ${tierClass(key)}">${(ring.kv_hit_rate * 100).toFixed(0)}% KV</span>
        </div>
        <svg class="ring-svg" viewBox="0 0 160 160" aria-label="${label} consistent hash ring">
          <circle cx="80" cy="80" r="52" fill="none" stroke="#cbd2df" stroke-width="2" stroke-dasharray="4 4" />
          <text x="80" y="77" text-anchor="middle" font-size="11" font-family="Space Grotesk" font-weight="700" fill="#556070">1.25x cap</text>
          <text x="80" y="92" text-anchor="middle" font-size="10" font-family="JetBrains Mono" fill="#7c8799">${ring.total_selections} calls</text>
          ${nodesSvg}
        </svg>
        <div class="ring-metrics mono">
          <div><span>KV hits</span><strong>${ring.kv_hits} / ${ring.total_selections}</strong></div>
          <div><span>Bounded spills</span><strong>${ring.load_spills}</strong></div>
          <div><span>Replicas</span><strong>${replicas.length}</strong></div>
        </div>
      </div>`;
    })
    .join("");

  const sc = stats.semantic_cache;
  const cbs = Object.values(stats.circuit_breakers || {});
  $("infra-cards").innerHTML = `
    <div class="infra-row">
      <span>Semantic Cache (${sc.redis_connected ? "Redis" : "In-Memory LRU"})</span>
      <span class="mono"><strong>${sc.entries}</strong> entries · ${(sc.hit_rate * 100).toFixed(1)}% hit · &ge;${sc.threshold}</span>
    </div>
    ${cbs
      .map(
        (cb) => `<div class="infra-row">
          <span>Circuit Breaker <code class="mono">${cb.name}</code></span>
          <span class="badge ${cb.state === "closed" ? "badge-teal" : "badge-amber"}">${cb.state.toUpperCase()} (${cb.failure_count} errs)</span>
        </div>`
      )
      .join("")}
  `;

  const td = stats.telemetry.tier_distribution || { small: 0, medium: 0, large: 0 };
  const total = Math.max(1, (td.small || 0) + (td.medium || 0) + (td.large || 0));
  const pS = ((td.small || 0) / total) * 100;
  const pM = ((td.medium || 0) / total) * 100;
  const pL = ((td.large || 0) / total) * 100;
  $("tier-stacked-bar").innerHTML = `
    <div style="width:${pS}%;background:var(--small)"></div>
    <div style="width:${pM}%;background:var(--medium)"></div>
    <div style="width:${pL}%;background:var(--large)"></div>
  `;
  $("tier-stacked-legend").innerHTML = `
    <span class="mono">Small ${pS.toFixed(0)}%</span>
    <span class="mono">Medium ${pM.toFixed(0)}%</span>
    <span class="mono">Large ${pL.toFixed(0)}%</span>
  `;
}

async function loadBenchmarks() {
  try {
    const res = await fetch("/v1/benchmarks");
    if (!res.ok) throw new Error("Run `uv run python benchmarks/run_benchmarks.py` first.");
    const data = await res.json();
    benchmarksLoaded = true;
    renderParetoChart(data.pareto_experiment);
    renderArchAblation(data.pareto_experiment.architecture_ablation || []);
    renderKvAblation(data.kv_cache_ablation);
    renderBurstBench(data.burst_load_test);
  } catch (err) {
    $("pareto-chart").innerHTML = `<p class="panel-subtitle">${err.message}</p>`;
  }
}

function renderParetoChart(pareto) {
  const W = 820;
  const H = 310;
  const pad = { l: 58, r: 24, t: 20, b: 44 };
  const innerW = W - pad.l - pad.r;
  const innerH = H - pad.t - pad.b;

  const xScale = (costPct) => pad.l + (costPct / 105) * innerW;
  const yScale = (accPct) => pad.t + ((102 - accPct) / 52) * innerH;

  const toPath = (pts) =>
    pts
      .map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.relative_cost_pct).toFixed(1)},${yScale(p.accuracy * 100).toFixed(1)}`)
      .join(" ");

  const mlPts = pareto.ml_pareto_curve;
  const heurPts = pareto.heuristic_pareto_curve;
  const bandit = pareto.linucb_bandit;
  const large = pareto.always_large;
  const small = pareto.always_small;
  const target95Y = yScale(large.accuracy * 95);

  const yTicks = [55, 65, 75, 85, 95, 100];
  const xTicks = [0, 20, 40, 60, 80, 100];

  $("pareto-legend").innerHTML = `
    <span class="legend-item"><span class="legend-swatch" style="background:#2563eb"></span>Calibrated ML</span>
    <span class="legend-item"><span class="legend-swatch" style="background:#ea580c"></span>Heuristic Length</span>
    <span class="legend-item"><span class="legend-swatch" style="background:#0d9488"></span>LinUCB Bandit</span>
    <span class="legend-item"><span class="legend-swatch" style="background:#111827"></span>Always-Large</span>
  `;

  $("pareto-chart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Cost versus Accuracy Pareto Frontier">
      ${yTicks
        .map(
          (t) => `<line x1="${pad.l}" y1="${yScale(t)}" x2="${W - pad.r}" y2="${yScale(t)}" stroke="#e2e6ee" stroke-dasharray="3 3" />
          <text x="${pad.l - 8}" y="${yScale(t) + 4}" text-anchor="end" font-size="11" font-family="JetBrains Mono" fill="#7c8799">${t}%</text>`
        )
        .join("")}
      ${xTicks
        .map(
          (t) => `<line x1="${xScale(t)}" y1="${pad.t}" x2="${xScale(t)}" y2="${H - pad.b}" stroke="#e2e6ee" stroke-dasharray="3 3" />
          <text x="${xScale(t)}" y="${H - pad.b + 16}" text-anchor="middle" font-size="11" font-family="JetBrains Mono" fill="#7c8799">${t}%</text>`
        )
        .join("")}
      <line x1="${pad.l}" y1="${target95Y}" x2="${W - pad.r}" y2="${target95Y}" stroke="#94a3b8" stroke-dasharray="5 4" stroke-width="1.5" />
      <text x="${W - pad.r - 4}" y="${target95Y - 6}" text-anchor="end" font-size="10.5" font-family="JetBrains Mono" fill="#556070">95% of 70B quality (${(large.accuracy * 95).toFixed(1)}%)</text>

      <path d="${toPath(heurPts)}" fill="none" stroke="#ea580c" stroke-width="2.2" stroke-dasharray="6 4" />
      <path d="${toPath(mlPts)}" fill="none" stroke="#2563eb" stroke-width="2.8" />

      ${mlPts
        .map(
          (p) => `<circle cx="${xScale(p.relative_cost_pct)}" cy="${yScale(p.accuracy * 100)}" r="4.2" fill="#2563eb" stroke="#ffffff" stroke-width="1.5">
            <title>Calibrated ML (τ=${p.threshold}): ${(p.accuracy * 100).toFixed(1)}% acc · ${p.cost_savings_pct.toFixed(1)}% saved</title>
          </circle>`
        )
        .join("")}
      ${heurPts
        .map(
          (p) => `<rect x="${xScale(p.relative_cost_pct) - 3.2}" y="${yScale(p.accuracy * 100) - 3.2}" width="6.4" height="6.4" fill="#ea580c">
            <title>Heuristic (τ=${p.threshold}): ${(p.accuracy * 100).toFixed(1)}% acc · ${p.cost_savings_pct.toFixed(1)}% saved</title>
          </rect>`
        )
        .join("")}

      <circle cx="${xScale(100 - bandit.cost_savings_pct)}" cy="${yScale(bandit.accuracy * 100)}" r="6.5" fill="#0d9488" stroke="#ffffff" stroke-width="2">
        <title>LinUCB Bandit: ${(bandit.accuracy * 100).toFixed(1)}% acc · ${bandit.cost_savings_pct.toFixed(1)}% saved</title>
      </circle>
      <circle cx="${xScale(100)}" cy="${yScale(large.accuracy * 100)}" r="5.5" fill="#111827">
        <title>Always-Large: ${(large.accuracy * 100).toFixed(1)}% acc</title>
      </circle>
      <circle cx="${xScale(100 - small.cost_savings_pct)}" cy="${yScale(small.accuracy * 100)}" r="5.5" fill="#6b7280">
        <title>Always-Small: ${(small.accuracy * 100).toFixed(1)}% acc · ${small.cost_savings_pct.toFixed(1)}% saved</title>
      </circle>

      <text x="${pad.l + innerW / 2}" y="${H - 6}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#556070">Relative Inference Cost (% of Always-Large Baseline)</text>
      <text x="16" y="${pad.t + innerH / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#556070" transform="rotate(-90 16 ${pad.t + innerH / 2})">Holdout Accuracy (%)</text>
    </svg>
  `;
}

function renderArchAblation(rows) {
  const target = $("arch-ablation-view");
  if (!target) return;
  if (!rows.length) {
    target.innerHTML = `<p class="panel-subtitle">Run benchmarks to generate architecture ablation data.</p>`;
    return;
  }
  const body = rows
    .map((r) => {
      const cls = r.architecture.includes("StrataRoute") ? "bench-highlight" : "";
      return `<tr class="${cls}">
        <td>${r.architecture}</td>
        <td class="num mono">${r.small_roc_auc.toFixed(4)}</td>
        <td class="num mono">${r.medium_roc_auc.toFixed(4)}</td>
        <td class="num mono">${r.small_ece.toFixed(4)}</td>
        <td class="num mono">${r.accuracy_at_072.toFixed(1)}%</td>
        <td class="num mono">${r.savings_at_95pct_quality.toFixed(1)}%</td>
        <td class="num mono">${r.p95_latency_ms.toFixed(2)} ms</td>
      </tr>`;
    })
    .join("");
  target.innerHTML = `
    <div class="table-wrap">
      <table class="bench-table">
        <thead>
          <tr>
            <th>Router Architecture</th>
            <th class="num">Small AUC</th>
            <th class="num">Med AUC</th>
            <th class="num">Small ECE</th>
            <th class="num">Acc (&tau;=0.72)</th>
            <th class="num">Saved @95% Q</th>
            <th class="num">p95 Latency</th>
          </tr>
        </thead>
        <tbody>${body}</tbody>
      </table>
    </div>
  `;
}

function renderKvAblation(kv) {
  const rows = Object.entries(kv)
    .map(([name, m]) => {
      const cls = name.includes("StrataRoute") ? "bench-highlight" : "";
      return `<tr class="${cls}">
        <td>${name}</td>
        <td class="num mono">${m.kv_hit_rate_pct.toFixed(1)}%</td>
        <td class="num mono">${m.p95_ttft_ms.toFixed(1)} ms</td>
        <td class="num mono">${m.avg_peak_imbalance_ratio.toFixed(2)}x</td>
      </tr>`;
    })
    .join("");

  $("kv-ablation-view").innerHTML = `
    <table class="bench-table">
      <thead>
        <tr>
          <th>Balancer</th>
          <th class="num">KV Hit</th>
          <th class="num">p95 TTFT</th>
          <th class="num">Peak Imbalance</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function renderBurstBench(burst) {
  const bl = burst.always_large_baseline;
  const sr = burst.strataroute_full_stack;
  const ttftDrop = ((1 - sr.ttft_p95_ms / bl.ttft_p95_ms) * 100).toFixed(1);

  $("burst-bench-view").innerHTML = `
    <div class="metric-compare-grid">
      <div class="compare-tile">
        <div class="kpi-label">p95 TTFT reduction</div>
        <div class="big mono accent-teal">-${ttftDrop}%</div>
        <div class="kpi-meta mono">${bl.ttft_p95_ms} ms &rarr; ${sr.ttft_p95_ms} ms</div>
      </div>
      <div class="compare-tile">
        <div class="kpi-label">Total cost saved</div>
        <div class="big mono accent-cobalt">${sr.cost_savings_pct.toFixed(1)}%</div>
        <div class="kpi-meta mono">Semantic hit ${(sr.semantic_cache_hit_rate * 100).toFixed(1)}%</div>
      </div>
    </div>
    <table class="bench-table">
      <thead>
        <tr>
          <th>Stack</th>
          <th class="num">p50 TTFT</th>
          <th class="num">p95 TTFT</th>
          <th class="num">p99 TTFT</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Always-Large</td>
          <td class="num mono">${bl.ttft_p50_ms} ms</td>
          <td class="num mono">${bl.ttft_p95_ms} ms</td>
          <td class="num mono">${bl.ttft_p99_ms} ms</td>
        </tr>
        <tr class="bench-highlight">
          <td>StrataRoute Full Stack</td>
          <td class="num mono">${sr.ttft_p50_ms} ms</td>
          <td class="num mono">${sr.ttft_p95_ms} ms</td>
          <td class="num mono">${sr.ttft_p99_ms} ms</td>
        </tr>
      </tbody>
    </table>
  `;
}

function boot() {
  initTabs();
  initPresets();

  $("user-prompt").addEventListener("input", () => schedulePreview(150));
  $("system-prompt").addEventListener("input", () => schedulePreview(150));
  $("policy-select").addEventListener("change", () => schedulePreview(0));
  $("threshold-slider").addEventListener("input", () => schedulePreview(40));

  $("send-btn").addEventListener("click", sendCompletion);
  $("burst-btn").addEventListener("click", runBurst);

  updateRoutePreview();
  refreshStats();
  setInterval(refreshStats, 5000);
}

boot();
