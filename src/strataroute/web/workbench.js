/**
 * Canonical client controller for the StrataRoute FastAPI workbench and benchmark switcher.
 * Connects to /v1/route, /v1/chat/completions, /v1/simulate-burst, and /v1/stats when served
 * by FastAPI, and degrades cleanly if opened statically from disk.
 */

const PRESETS = [
  {
    sysLabel: "Concise assistant",
    system: "You are a concise, accurate AI assistant.",
    prompt: "What is the capital of France? Answer in one sentence.",
  },
  {
    sysLabel: "Structured extraction",
    system: "You are a structured data extraction engine. Output valid JSON without extra commentary.",
    prompt:
      "Summarize the following notes into 3 concise bullet points:\n\nLast quarter, the retail analytics team migrated 14 regional dashboards from legacy CSV exports to automated daily reports. Store managers reported faster load times and fewer manual formatting errors across the Midwest and Northeast branches.",
  },
  {
    sysLabel: "Distributed systems",
    system: "You are a senior distributed systems engineer. Provide clear, verified technical answers.",
    prompt:
      "Implement a thread-safe LRU cache in Python with TTL expiration and O(1) get/put operations. Include time and space complexity analysis.",
  },
  {
    sysLabel: "Formal math tutor",
    system: "You are an expert competitive programmer and formal mathematics tutor.",
    prompt: "Prove that there are infinitely many primes congruent to 3 mod 4. Show every step rigorously.",
  },
  {
    sysLabel: "Distributed systems",
    system: "You are a senior distributed systems engineer. Provide clear, verified technical answers.",
    prompt:
      "Design a multi-region, fault-tolerant distributed LLM inference serving architecture on Kubernetes addressing prefix-aware routing without hotspots, KEDA autoscaling on queue depth and p95 TTFT, and graceful spot GPU preemption handling.",
  },
  {
    sysLabel: "Structured extraction",
    system: "You are a structured data extraction engine. Output valid JSON without extra commentary.",
    prompt:
      'Classify this ticket into [billing, bug, shipping, praise] and output JSON: "Invoice #3310 for $420.50 was paid via ACH transfer on March 4."',
  },
  {
    sysLabel: "Distributed systems",
    system: "You are a senior distributed systems engineer. Provide clear, verified technical answers.",
    prompt: "Write an SQL query using window functions to compute a 7-day rolling retention rate per signup cohort.",
  },
  {
    sysLabel: "Formal math tutor",
    system: "You are an expert competitive programmer and formal mathematics tutor.",
    prompt: "Prove the FLP impossibility theorem intuition for asynchronous consensus with one faulty process.",
  },
  {
    sysLabel: "Customer support",
    system: "You are a helpful customer support agent for an enterprise cloud platform.",
    prompt:
      'Rewrite this message politely for an external customer email: "Order #84921 arrived two days late and the box was dented."',
  },
];

const BENCH_CHARTS = {
  pareto: {
    src: "assets/pareto_frontier.png",
    alt: "Cost versus accuracy Pareto frontier comparing StrataRoute Calibrated ML, LinUCB bandit, and the heuristic length baseline across 600 holdout prompts",
  },
  kv: {
    src: "assets/kv_cache_ablation.png",
    alt: "KV-cache ablation showing bounded-load 1.25x prefix hashing achieving 87.6% KV hit rate and 180 ms p95 TTFT versus 1,040 ms unbounded",
  },
  burst: {
    src: "assets/burst_latency_breakdown.png",
    alt: "240-request bursty traffic load test showing lower TTFT latency and higher throughput across 8B, 32B, and 70B tiers",
  },
};

const TIER_RANK = { small: 0, medium: 1, large: 2 };
const TIER_SIZE = { small: "8B", medium: "32B", large: "70B" };

const $ = (id) => document.getElementById(id);
const IS_STATIC_FILE = window.location.protocol === "file:";

let previewTimer = null;
let previewAbort = null;
let lastPayloadJson = null;

function clamp01(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(1, n));
}

function tierLabel(tier) {
  const key = String(tier || "small").toLowerCase();
  return `${key.toUpperCase()} (${TIER_SIZE[key] || "?"})`;
}

function setError(message) {
  const el = $("wb-error");
  if (!el) return;
  if (!message) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.textContent = message;
  el.hidden = false;
}

function setStale(isStale) {
  const box = $("wb-out-box");
  const tag = $("wb-stale-tag");
  if (box) box.classList.toggle("is-stale", isStale);
  if (tag) tag.hidden = !isStale;
}

function renderMeta(items) {
  const container = $("wb-meta-line");
  if (!container) return;
  container.replaceChildren();
  for (const item of items) {
    if (!item) continue;
    const span = document.createElement("span");
    if (item.label) {
      span.append(document.createTextNode(`${item.label}: `));
    }
    const bold = document.createElement("b");
    bold.textContent = item.value;
    span.append(bold);
    container.append(span);
  }
}

function renderTelemetry(stats) {
  if (!stats) return;
  const providerEl = $("wb-provider-badge");
  if (providerEl) {
    providerEl.textContent = `Provider: ${stats.provider || "simulator"}`;
  }
  const tel = stats.telemetry;
  const liveEl = $("wb-live-stats");
  if (!tel || !liveEl) return;

  liveEl.replaceChildren();
  if (tel.total_requests > 0) {
    const parts = [
      ["Session: ", `${tel.total_requests}`],
      [" reqs · ", `${tel.cost_savings_pct.toFixed(1)}%`],
      [" saved · p95 TTFT ", `${tel.ttft_p95_ms.toFixed(1)} ms`],
    ];
    for (const [prefix, strongVal] of parts) {
      liveEl.append(document.createTextNode(prefix));
      const b = document.createElement("b");
      b.textContent = strongVal;
      liveEl.append(b);
    }
  } else {
    liveEl.append(document.createTextNode("Session: "));
    const b = document.createElement("b");
    b.textContent = "0";
    liveEl.append(b, document.createTextNode(" reqs · Ready"));
  }
}

function updateProbabilityBars(pSmall, pMed) {
  const s = clamp01(pSmall);
  const m = clamp01(pMed);
  const psVal = $("wb-ps-val");
  const pmVal = $("wb-pm-val");
  const psBar = $("wb-ps-bar");
  const pmBar = $("wb-pm-bar");
  if (psVal) psVal.textContent = `${(s * 100).toFixed(1)}%`;
  if (pmVal) pmVal.textContent = `${(m * 100).toFixed(1)}%`;
  if (psBar) psBar.style.transform = `scaleX(${s})`;
  if (pmBar) pmBar.style.transform = `scaleX(${m})`;
}

function updateComparison(selectedTier, heuristicTier, policyValue) {
  const srEl = $("wb-cmp-sr");
  const heurEl = $("wb-cmp-heur");
  const noteEl = $("wb-cmp-note");
  if (!srEl || !heurEl || !noteEl) return;

  srEl.textContent = tierLabel(selectedTier);
  heurEl.textContent = tierLabel(heuristicTier);

  const srRank = TIER_RANK[selectedTier] ?? 0;
  const heurRank = TIER_RANK[heuristicTier] ?? 0;

  if (policyValue === "heuristic") {
    noteEl.textContent = "Inspecting length baseline directly";
  } else if (srRank > heurRank) {
    noteEl.textContent = "Catches hard prompt that length baseline under-routes";
  } else if (srRank < heurRank) {
    noteEl.textContent = "Saves spend where length baseline over-provisions";
  } else {
    noteEl.textContent = "Both agree on this prompt";
  }
}

function updateJsonPanel(payload) {
  lastPayloadJson = payload;
  const pre = $("wb-raw-json");
  if (pre && !pre.hidden && payload) {
    pre.textContent = JSON.stringify(payload, null, 2);
  }
}

function getMessages() {
  const sysText = ($("wb-system")?.value || "").trim();
  const promptText = ($("wb-prompt")?.value || "").trim();
  const messages = [];
  if (sysText) {
    messages.push({ role: "system", content: sysText });
  }
  messages.push({ role: "user", content: promptText });
  return { sysText, promptText, messages };
}

function updateSystemPreview(labelOverride) {
  const previewEl = $("wb-sys-preview");
  if (!previewEl) return;
  if (labelOverride) {
    previewEl.textContent = labelOverride;
    return;
  }
  const val = ($("wb-system")?.value || "").trim();
  if (!val) {
    previewEl.textContent = "No system prompt";
  } else {
    previewEl.textContent = val.length > 34 ? `${val.slice(0, 34)}...` : val;
  }
}

async function parseErrorDetail(res) {
  try {
    const body = await res.json();
    if (typeof body?.detail === "string") return body.detail;
    if (Array.isArray(body?.detail) && body.detail[0]?.msg) return body.detail[0].msg;
  } catch {
    // Non-JSON error body
  }
  return `HTTP ${res.status}`;
}

async function fetchRoutePreview(messages, tau, policy, signal) {
  const res = await fetch("/v1/route", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      messages,
      quality_threshold: tau,
      router_policy: policy,
    }),
  });
  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  return res.json();
}

async function previewRoute({ markStale = true } = {}) {
  const tauEl = $("wb-tau");
  const policyEl = $("wb-policy");
  if (!tauEl || !policyEl) return;

  const tau = Number(tauEl.value);
  const tauValEl = $("wb-tau-val");
  if (tauValEl) tauValEl.textContent = tau.toFixed(2);

  const pinSmall = $("wb-pin-small");
  if (pinSmall) pinSmall.style.left = `${tau * 100}%`;

  if (markStale) setStale(true);

  const { promptText, messages } = getMessages();
  if (!promptText) {
    setError("Enter a prompt to preview routing probabilities.");
    return;
  }
  if (IS_STATIC_FILE) return;

  if (previewAbort) previewAbort.abort();
  previewAbort = new AbortController();
  const { signal } = previewAbort;

  try {
    const selectedPolicy = policyEl.value;
    const primaryPromise = fetchRoutePreview(messages, tau, selectedPolicy, signal);
    const heuristicPromise =
      selectedPolicy === "heuristic"
        ? primaryPromise
        : fetchRoutePreview(messages, tau, "heuristic", signal);

    const [primary, heuristic] = await Promise.all([primaryPromise, heuristicPromise]);

    setError("");
    const badge = $("wb-tier-badge");
    if (badge) badge.textContent = `${primary.selected_tier.toUpperCase()} · ${primary.model_id}`;

    updateProbabilityBars(primary.p_small_succeeds, primary.p_medium_succeeds);
    updateComparison(primary.selected_tier, heuristic.selected_tier, selectedPolicy);
    renderMeta([
      { label: "Replica", value: primary.recommended_replica },
      { label: "Prefix", value: primary.prefix_hash },
      { label: "Router", value: `${primary.decision_latency_ms.toFixed(2)} ms` },
    ]);
    updateJsonPanel({ preview: primary, length_baseline: heuristic });
  } catch (err) {
    if (err?.name === "AbortError") return;
    setError(`Live preview unavailable (${err.message}). Verify the FastAPI gateway is running.`);
  }
}

async function executeRoute() {
  const btn = $("wb-send-btn");
  const { promptText, messages } = getMessages();
  if (!promptText) {
    setError("Enter a prompt before sending a request through the gateway.");
    $("wb-prompt")?.focus();
    return;
  }
  if (IS_STATIC_FILE) {
    setError("Opened as a static file. Start FastAPI with uvicorn to execute live completions.");
    return;
  }

  setError("");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Routing...";
  }

  try {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "auto",
        messages,
        quality_threshold: Number($("wb-tau")?.value || 0.72),
        router_policy: $("wb-policy")?.value || "calibrated_ml",
        enable_cascade: Boolean($("wb-cascade")?.checked),
        bypass_cache: Boolean($("wb-bypass-cache")?.checked),
        client_id: "web-workbench",
      }),
    });
    if (!res.ok) {
      throw new Error(await parseErrorDetail(res));
    }

    const data = await res.json();
    const rt = data.routing;
    setStale(false);

    const badge = $("wb-tier-badge");
    if (badge) badge.textContent = `${rt.final_tier.toUpperCase()} · ${rt.model_id}`;
    updateProbabilityBars(rt.p_small_succeeds, rt.p_medium_succeeds);

    const outEl = $("wb-output");
    if (outEl) outEl.textContent = data.choices?.[0]?.message?.content || "";

    const savedPct =
      rt.baseline_large_cost_usd > 0
        ? ((rt.cost_saved_usd / rt.baseline_large_cost_usd) * 100).toFixed(1)
        : "0.0";

    const metaItems = [
      { label: "Replica", value: rt.replica_id },
      { label: "TTFT", value: `${rt.ttft_ms.toFixed(1)} ms` },
      { label: "Saved", value: `${savedPct}%` },
    ];
    if (rt.semantic_cache_hit) {
      metaItems.push({ value: "Semantic hit" });
    } else if (rt.kv_cache_hit) {
      metaItems.push({ value: "KV hit" });
    }
    if (rt.escalated) {
      metaItems.push({ value: `Cascaded (${rt.selected_tier} -> ${rt.final_tier})` });
    }
    renderMeta(metaItems);
    updateJsonPanel(data);
    await syncStats();
  } catch (err) {
    setError(`Gateway request failed (${err.message}).`);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Send prompt";
    }
  }
}

async function runLiveBurst() {
  const btn = $("wb-burst-btn");
  if (IS_STATIC_FILE) {
    setError("Opened as a static file. Start FastAPI with uvicorn to run traffic bursts.");
    return;
  }
  setError("");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Running 20-request burst...";
  }
  try {
    const q = encodeURIComponent($("wb-tau")?.value || "0.72");
    const p = encodeURIComponent($("wb-policy")?.value || "calibrated_ml");
    const res = await fetch(`/v1/simulate-burst?n_requests=20&router_policy=${p}&quality_threshold=${q}`, {
      method: "POST",
    });
    if (!res.ok) throw new Error(await parseErrorDetail(res));
    const data = await res.json();
    renderTelemetry(data.stats);
  } catch (err) {
    setError(`Burst simulation failed (${err.message}).`);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Run 20-request burst";
    }
  }
}

async function syncStats() {
  if (IS_STATIC_FILE) return;
  try {
    const res = await fetch("/v1/stats");
    if (res.ok) renderTelemetry(await res.json());
  } catch {
    // Non-blocking background telemetry check
  }
}

async function copyText(text, button, defaultLabel) {
  try {
    await navigator.clipboard.writeText(text);
    if (button) {
      button.textContent = "Copied";
      setTimeout(() => {
        button.textContent = defaultLabel;
      }, 1600);
    }
  } catch {
    setError("Clipboard permission denied by browser.");
  }
}

function buildCurlCommand() {
  const origin = IS_STATIC_FILE ? "http://127.0.0.1:8088" : window.location.origin;
  const { messages } = getMessages();
  const payload = {
    model: "auto",
    messages,
    quality_threshold: Number($("wb-tau")?.value || 0.72),
    router_policy: $("wb-policy")?.value || "calibrated_ml",
    enable_cascade: Boolean($("wb-cascade")?.checked),
    bypass_cache: Boolean($("wb-bypass-cache")?.checked),
  };
  const escaped = JSON.stringify(payload).replace(/'/g, "'\\''");
  return `curl -X POST ${origin}/v1/chat/completions -H "Content-Type: application/json" -d '${escaped}'`;
}

function selectPreset(index) {
  const item = PRESETS[index];
  if (!item) return;

  const buttons = document.querySelectorAll("#wb-preset-rows .wb-preset");
  buttons.forEach((btn) => {
    btn.setAttribute("aria-pressed", String(Number(btn.dataset.preset) === index));
  });

  const mobileSelect = $("wb-preset-select");
  if (mobileSelect) mobileSelect.value = String(index);

  const systemEl = $("wb-system");
  const promptEl = $("wb-prompt");
  if (systemEl) systemEl.value = item.system;
  if (promptEl) promptEl.value = item.prompt;
  updateSystemPreview(item.sysLabel);

  previewRoute({ markStale: true });
}

function initFilters() {
  const filterBtns = document.querySelectorAll(".wb-filter[data-filter]");
  const rows = document.querySelectorAll("#wb-preset-rows > li");
  filterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const tier = btn.dataset.filter || "all";
      filterBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      rows.forEach((li) => {
        const presetBtn = li.querySelector(".wb-preset");
        const rowTier = presetBtn?.dataset.tier || "";
        li.hidden = tier !== "all" && rowTier !== tier;
      });
    });
  });
}

function initBenchmarkTabs() {
  const tabs = Array.from(document.querySelectorAll(".bench-tab[data-chart]"));
  const img = $("bench-img");
  if (!tabs.length || !img) return;

  const activate = (tab) => {
    const key = tab.dataset.chart;
    const spec = BENCH_CHARTS[key];
    if (!spec) return;
    tabs.forEach((t) => {
      const active = t === tab;
      t.setAttribute("aria-selected", String(active));
      t.tabIndex = active ? 0 : -1;
    });
    img.src = spec.src;
    img.alt = spec.alt;
  };

  tabs.forEach((tab, idx) => {
    tab.tabIndex = idx === 0 ? 0 : -1;
    tab.addEventListener("click", () => activate(tab));
    tab.addEventListener("keydown", (e) => {
      let nextIdx = null;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx !== null) {
        e.preventDefault();
        activate(tabs[nextIdx]);
        tabs[nextIdx].focus();
      }
    });
  });
}

function init() {
  initFilters();
  initBenchmarkTabs();

  document.querySelectorAll("#wb-preset-rows .wb-preset").forEach((btn) => {
    btn.addEventListener("click", () => selectPreset(Number(btn.dataset.preset)));
  });

  $("wb-preset-select")?.addEventListener("change", (e) => {
    selectPreset(Number(e.target.value));
  });

  $("wb-prompt")?.addEventListener("input", () => {
    clearTimeout(previewTimer);
    previewTimer = setTimeout(() => previewRoute({ markStale: true }), 140);
  });

  $("wb-prompt")?.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      executeRoute();
    }
  });

  $("wb-system")?.addEventListener("input", () => {
    updateSystemPreview();
    clearTimeout(previewTimer);
    previewTimer = setTimeout(() => previewRoute({ markStale: true }), 180);
  });

  $("wb-tau")?.addEventListener("input", () => {
    clearTimeout(previewTimer);
    previewTimer = setTimeout(() => previewRoute({ markStale: true }), 40);
  });

  $("wb-policy")?.addEventListener("change", () => previewRoute({ markStale: true }));
  $("wb-send-btn")?.addEventListener("click", executeRoute);
  $("wb-burst-btn")?.addEventListener("click", runLiveBurst);

  $("wb-copy-curl")?.addEventListener("click", (e) => {
    copyText(buildCurlCommand(), e.currentTarget, "Copy curl");
  });

  $("wb-toggle-json")?.addEventListener("click", (e) => {
    const pre = $("wb-raw-json");
    if (!pre) return;
    const willOpen = pre.hidden;
    pre.hidden = !willOpen;
    e.currentTarget.setAttribute("aria-expanded", String(willOpen));
    e.currentTarget.textContent = willOpen ? "Hide JSON" : "Inspect JSON";
    if (willOpen) {
      pre.textContent = lastPayloadJson
        ? JSON.stringify(lastPayloadJson, null, 2)
        : "// Click Send prompt or adjust controls to inspect live JSON.";
    }
  });

  $("deploy-copy-btn")?.addEventListener("click", (e) => {
    const code = $("deploy-code")?.textContent?.trim() || "";
    copyText(code, e.currentTarget, "Copy commands");
  });

  if (!IS_STATIC_FILE) {
    syncStats();
    previewRoute({ markStale: false });
  }
}

init();
