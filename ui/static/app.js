"use strict";

// HireSense recruiter console. Talks only to the HireSense HTTP API on the same origin.
// Every piece of profile or model text is inserted as text, never as HTML: profiles can
// contain hostile instructions, and this page must not run or render any of them.

const STORAGE_KEY = "hiresense.console.runs";
const STATUS_LABELS = {
  parsing: ["Reading the brief", "accent"],
  awaiting_clarification: ["Needs your answers", "warn"],
  planning: ["Planning", "accent"],
  acting: ["Searching", "accent"],
  observing: ["Reading results", "accent"],
  reflecting: ["Deciding next step", "accent"],
  awaiting_requirement_approval: ["Needs your decision", "warn"],
  assessing: ["Judging candidates", "accent"],
  awaiting_approval: ["Draft ready for review", "warn"],
  saved: ["Saved", "good"],
  rejected: ["Rejected", "bad"],
  failed: ["Stopped", "bad"],
};

const state = {
  runs: loadRuns(),
  samples: [],
  sampleId: null,
  run: null,
  results: null,
  trace: [],
  tab: "shortlist",
  openSteps: new Set(),
};

// ---------- small helpers ----------

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.className = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

const $ = (id) => document.getElementById(id);
const money = (usd) => `$${(usd || 0).toFixed(4)}`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function badge(text, tone) {
  return h("span", { class: `badge ${tone || ""}` }, text);
}

function statusBadge(status) {
  const [label, tone] = STATUS_LABELS[status] || [status, ""];
  return badge(label, tone);
}

function toast(message, tone) {
  const el = $("toast");
  el.textContent = message;
  el.className = `toast ${tone || ""}`;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.add("hidden"), 7000);
}

function loadRuns() {
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY)) || []; } catch { return []; }
}

function saveRuns() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state.runs.slice(0, 30)));
}

// ---------- API ----------

async function api(method, path, body) {
  const headers = { Accept: "application/json" };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  // Every write carries an Idempotency-Key, as a real client should: a retried request
  // returns the first response instead of running the agent twice.
  if (method !== "GET") headers["Idempotency-Key"] = crypto.randomUUID();
  const response = await fetch(path, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await response.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!response.ok) {
    const detail = data && data.detail
      ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail))
      : `${response.status} ${response.statusText}`;
    throw new Error(detail);
  }
  return data;
}

// While the agent works (a request can take 10-60 seconds), show elapsed time and, when the
// run is known, its latest trace steps as they are written.
async function withBusy(title, runId, work) {
  const overlay = $("busy");
  const feed = $("busy-feed");
  $("busy-title").textContent = title;
  feed.replaceChildren();
  overlay.classList.remove("hidden");
  const started = performance.now();
  let seen = 0;
  const tick = setInterval(() => {
    const seconds = Math.round((performance.now() - started) / 1000);
    $("busy-detail").textContent = `${seconds}s elapsed`;
  }, 500);
  const poll = runId ? setInterval(async () => {
    try {
      const steps = await api("GET", `/runs/${runId}/trace`);
      for (const step of steps.slice(seen)) {
        feed.prepend(h("li", {}, `${step.seq}. ${step.action}: ${step.decision || ""}`.slice(0, 160)));
      }
      seen = steps.length;
    } catch { /* the run may be busy; try again on the next tick */ }
  }, 1500) : null;
  try {
    return await work();
  } finally {
    clearInterval(tick);
    if (poll) clearInterval(poll);
    overlay.classList.add("hidden");
  }
}

async function refresh(runView) {
  state.run = runView;
  const [results, trace] = await Promise.all([
    api("GET", `/runs/${runView.run_id}/results`),
    api("GET", `/runs/${runView.run_id}/trace`),
  ]);
  state.results = results;
  state.trace = trace;
  const known = state.runs.find((r) => r.run_id === runView.run_id);
  if (known) known.status = runView.status;
  saveRuns();
  render();
}

async function act(title, method, path, body) {
  const runId = state.run && state.run.run_id;
  try {
    const view = await withBusy(title, runId, () => api(method, path, body));
    await refresh(view);
  } catch (error) {
    toast(error.message);
  }
}

// ---------- actions ----------

async function startRun() {
  const text = $("brief").value.trim();
  if (!text) { toast("Write a brief first.", "info"); return; }
  const sample = state.samples.find((s) => s.id === state.sampleId && s.text === text);
  try {
    const view = await withBusy("Reading the brief and searching…", null, () =>
      api("POST", "/runs", { brief_text: text, brief_id: sample ? sample.id : null }));
    state.runs.unshift({
      run_id: view.run_id,
      title: sample ? `${sample.id}: ${text}` : text,
      status: view.status,
      at: new Date().toISOString(),
    });
    state.tab = "shortlist";
    state.openSteps.clear();
    await refresh(view);
  } catch (error) {
    toast(error.message);
  }
}

async function openRun(runId) {
  try {
    state.tab = "shortlist";
    state.openSteps.clear();
    await refresh(await api("GET", `/runs/${runId}`));
  } catch (error) {
    toast(`Could not open the run: ${error.message}`);
  }
}

// ---------- rendering ----------

function render() {
  renderRunList();
  const main = $("main");
  if (!state.run) return;
  main.replaceChildren(renderHeader(), renderAction(), renderTabs());
}

function renderRunList() {
  const list = $("run-list");
  if (!state.runs.length) {
    list.replaceChildren(h("li", { class: "empty" }, "No runs yet."));
    return;
  }
  list.replaceChildren(...state.runs.map((r) => h("li", {
    class: state.run && state.run.run_id === r.run_id ? "active" : "",
    onclick: () => openRun(r.run_id),
    title: r.title,
  },
  h("div", { class: "run-title" }, r.title),
  h("div", { class: "run-meta" },
    (STATUS_LABELS[r.status] || [r.status])[0], " · ",
    new Date(r.at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })))));
}

function renderHeader() {
  const run = state.run;
  const entry = state.runs.find((r) => r.run_id === run.run_id);
  const brief = entry ? entry.title.replace(/^B\d: /, "") : "";
  const usage = run.usage;
  return h("section", { class: "card run-header" },
    h("div", { class: "row" },
      statusBadge(run.status),
      run.brief_id ? badge(run.brief_id, "accent") : null,
      run.partial ? badge("partial: stopped by a limit", "warn") : null,
      h("span", { class: "muted mono", style: "margin-left:auto" }, run.run_id)),
    brief ? h("div", { class: "brief" }, brief) : null,
    h("div", { class: "stats" },
      h("span", {}, h("strong", {}, usage.steps), " steps"),
      h("span", {}, h("strong", {}, (usage.tokens_in + usage.tokens_out).toLocaleString()), " tokens"),
      h("span", {}, h("strong", {}, money(usage.cost_usd)), " LLM cost"),
      run.stop_reason ? h("span", {}, "Stopped because: ", h("strong", {}, run.stop_reason)) : null));
}

function renderAction() {
  const run = state.run;
  const id = run.run_id;
  switch (run.status) {
    case "awaiting_clarification": return renderClarify(id);
    case "awaiting_requirement_approval": return renderRequirementDecision(id);
    case "awaiting_approval": return renderReview(id);
    case "saved":
      return h("section", { class: "card action good" },
        h("h3", {}, "Shortlist saved"),
        h("p", {}, "Approved by you and saved through the MCP profile server."),
        h("p", { class: "muted" }, "Shortlist id: ", h("span", { class: "mono" }, run.saved_shortlist_id || "")));
    case "rejected":
      return h("section", { class: "card action bad" },
        h("h3", {}, "Draft rejected"), h("p", {}, "Nothing was saved."));
    case "failed":
      return h("section", { class: "card action bad" },
        h("h3", {}, "The run stopped"),
        h("p", {}, run.stop_reason || "No reason recorded."),
        h("p", { class: "muted" }, "Nothing was saved. Try rewording the brief or answering the questions differently."));
    default:
      return h("section", { class: "card action" }, h("p", {}, `Status: ${run.status}`));
  }
}

function renderClarify(id) {
  const questions = state.run.clarifying_questions;
  const inputs = questions.map(() => h("textarea", { rows: 2, maxlength: 1000, placeholder: "Your answer" }));
  const submit = () => {
    const answers = questions
      .map((question, i) => ({ question, answer: inputs[i].value.trim() }))
      .filter((a) => a.answer);
    if (!answers.length) { toast("Answer at least one question.", "info"); return; }
    act("Reading your answers and searching…", "POST", `/runs/${id}/clarify`, { answers });
  };
  return h("section", { class: "card action warn" },
    h("h3", {}, "The brief is unclear: the agent asks before searching"),
    h("p", { class: "muted" }, "Answer what you can; leave the rest blank."),
    ...questions.map((q, i) => h("div", { class: "question" }, h("div", { class: "q" }, q), inputs[i])),
    h("div", { class: "row end" }, h("button", { class: "btn primary", onclick: submit }, "Send answers")));
}

function renderRequirementDecision(id) {
  const change = state.run.pending_change;
  const decide = (approve) => act(
    approve ? "Applying the change and searching again…" : "Keeping the brief as written…",
    "POST", `/runs/${id}/requirements/approve`, { approve });
  return h("section", { class: "card action warn" },
    h("h3", {}, "A change to the requirements needs your decision"),
    change ? h("p", {}, h("strong", {}, change.change),
      ` (proposed by ${change.proposed_by === "agent" ? "the agent" : "your feedback"})`) : null,
    change ? h("p", { class: "muted" }, change.reason) : null,
    change && change.candidates_it_would_qualify
      ? h("p", {}, `Would qualify ${plural(change.candidates_it_would_qualify, "more candidate")} already read.`) : null,
    state.results && state.results.scenarios ? renderScenario(state.results.scenarios, true) : null,
    h("p", { class: "muted" }, "Nothing changes unless you approve."),
    h("div", { class: "row end" },
      h("button", { class: "btn", onclick: () => decide(false) }, "Keep as written"),
      h("button", { class: "btn primary", onclick: () => decide(true) }, "Approve the change")));
}

function renderReview(id) {
  const draft = state.results && state.results.results;
  const feedback = h("textarea", { rows: 2, maxlength: 2000, placeholder: "Tell the agent what to change…" });
  const reason = h("input", { type: "text", maxlength: 1000, placeholder: "Reason for rejecting", class: "hidden" });
  const examples = [];
  if (draft && draft.members.length) {
    const last = draft.members[draft.members.length - 1].profile_id;
    examples.push(`Drop ${last}`, `Rank ${draft.members[0].profile_id} lower`);
  }
  examples.push("Prefer candidates with fintech experience");
  const must = (state.run.requirements || []).find((r) => r.kind === "must" && r.category === "skill");
  if (must) examples.push(`Make '${must.text}' optional`);
  const rejectBtn = h("button", { class: "btn danger", onclick: () => {
    if (reason.classList.contains("hidden")) { reason.classList.remove("hidden"); reason.focus(); return; }
    if (!reason.value.trim()) { toast("Give a reason for rejecting.", "info"); return; }
    act("Rejecting the draft…", "POST", `/runs/${id}/reject`, { reason: reason.value.trim() });
  } }, "Reject…");
  return h("section", { class: "card action" },
    h("h3", {}, "Review the draft"),
    h("p", { class: "muted" },
      draft ? `${plural(draft.members.length, "candidate")} on the shortlist, ${draft.provisional.length} provisional. ` : "",
      "Check the evidence below, steer the agent with feedback, then approve to save."),
    h("label", { class: "label" }, "Feedback (changes this run only)"),
    feedback,
    h("div", { class: "examples" }, "Try: ", ...examples.map((text) =>
      h("button", { class: "chip", onclick: () => { feedback.value = text; feedback.focus(); } }, text))),
    h("div", { class: "row", style: "margin-top:12px" },
      h("button", { class: "btn", onclick: () => {
        const text = feedback.value.trim();
        if (!text) { toast("Write some feedback first.", "info"); return; }
        act("Applying your feedback…", "POST", `/runs/${id}/refine`, { feedback: text });
      } }, "Send feedback"),
      h("span", { style: "flex:1" }),
      reason,
      rejectBtn,
      h("button", { class: "btn good", onclick: () =>
        act("Saving through the MCP server…", "POST", `/runs/${id}/approve`) }, "Approve & save")));
}

function renderTabs() {
  const draft = state.results && state.results.results;
  const tabs = [
    ["shortlist", "Candidates", draft ? draft.members.length + draft.provisional.length : null],
    ["requirements", "Requirements", state.run.requirements.length],
    ["scenario", "Scenario comparison", state.results && state.results.scenarios ? 1 : null],
    ["feedback", "Feedback", state.results ? state.results.feedback.length : null],
    ["trace", "Trace", state.trace.length],
  ].filter(([key, , count]) => key !== "scenario" || count);
  if (!tabs.some(([key]) => key === state.tab)) state.tab = "shortlist";
  const body = {
    shortlist: renderCandidates,
    requirements: renderRequirements,
    scenario: () => renderScenario(state.results.scenarios, false),
    feedback: renderFeedback,
    trace: renderTrace,
  }[state.tab]();
  return h("section", { class: "card" },
    h("div", { class: "tabs" }, ...tabs.map(([key, label, count]) => h("button", {
      class: `tab ${state.tab === key ? "active" : ""}`,
      onclick: () => { state.tab = key; render(); },
    }, label, count !== null ? h("span", { class: "count" }, count) : null))),
    body);
}

function renderCandidates() {
  const draft = state.results && state.results.results;
  if (!draft) return h("p", { class: "muted" }, "No draft yet: the agent hasn't finished searching.");
  const all = [...draft.members, ...draft.provisional];
  const top = Math.max(...all.map((c) => c.strength || 0), 1e-9);
  const reasons = Object.entries(draft.exclusion_reasons || {})
    .map(([reason, n]) => `${reason.replaceAll("_", " ")}: ${n}`).join(", ");
  return h("div", {},
    h("div", { class: "section-title" },
      h("h3", {}, "Shortlist ", h("span", { class: "muted" }, "(every must-have met)")),
      h("span", { class: "muted" }, plural(draft.members.length, "candidate"))),
    draft.members.length
      ? h("div", { class: "cands" }, ...draft.members.map((c) => renderCandidate(c, top)))
      : h("p", { class: "muted" }, "Nobody meets every must-have yet."),
    draft.more_qualified_ids && draft.more_qualified_ids.length
      ? h("p", { class: "muted" }, `Also qualified, beyond the top five: ${draft.more_qualified_ids.join(", ")}`) : null,
    h("div", { class: "section-title" },
      h("h3", {}, "Provisional ", h("span", { class: "muted" }, "(nothing failed; something unconfirmed)")),
      h("span", { class: "muted" }, plural(draft.provisional.length, "candidate"))),
    draft.provisional.length
      ? h("div", { class: "cands" }, ...draft.provisional.map((c) => renderCandidate(c, top)))
      : h("p", { class: "muted" }, "None."),
    h("dl", { class: "kv" },
      h("dt", {}, "Assessed"), h("dd", {}, draft.assessed),
      h("dt", {}, "Excluded"), h("dd", {}, `${draft.excluded}${reasons ? ` (${reasons})` : ""}`),
      draft.unchecked_ids && draft.unchecked_ids.length ? [
        h("dt", {}, "Not checked"),
        h("dd", {}, `${draft.unchecked_ids.length} (the LLM check limit ran out; not excluded): `,
          h("span", { class: "mono" }, draft.unchecked_ids.join(", "))),
      ] : null,
      h("dt", {}, "Stop reason"), h("dd", {}, draft.stop_reason)));
}

function renderCandidate(c, top) {
  const flags = (c.flags || []).map((f) => badge(f, f === "injection" || f === "contradiction" ? "bad" : "warn"));
  const width = c.strength ? Math.max(4, Math.round((100 * c.strength) / top)) : 0;
  return h("article", { class: `cand ${c.standing}` },
    h("div", { class: "cand-head" },
      h("span", { class: "rank" }, `${c.rank}.`),
      h("span", { class: "pid" }, c.profile_id),
      h("span", { class: "cand-title" }, c.title || "No title"),
      h("span", { class: "cand-city" }, c.city ? `· ${c.city}` : "· city unknown"),
      ...flags,
      c.strength !== null && c.strength !== undefined ? h("span", { class: "strength", title: "Cross-encoder evidence strength, relative to the strongest listed" },
        "evidence", h("span", { class: "bar" }, h("span", { style: `width:${width}%` }))) : null),
    c.rationale ? h("p", { class: "rationale" }, c.rationale) : null,
    c.evidence.length ? h("ul", { class: "evidence" }, ...c.evidence.map((e) => h("li", {},
      h("span", { class: "req" }, `${e.requirement_id} ${e.requirement}`),
      h("div", { class: "quote" }, `"${e.quote}"`),
      h("span", { class: "src" }, `${e.source_field} · decided by ${e.decided_by}`)))) : null,
    c.unconfirmed && c.unconfirmed.length
      ? h("div", { class: "unconfirmed" }, "Still to confirm: ", c.unconfirmed.join("; ")) : null,
    c.preferences_met && c.preferences_met.length
      ? h("div", { class: "muted", style: "margin-top:6px;font-size:13px" }, "Preferences met: ", c.preferences_met.join("; ")) : null);
}

function renderRequirements() {
  const kinds = { must: ["must", "bad"], preference: ["preference", "accent"], inferred: ["inferred", ""] };
  return h("table", {},
    h("thead", {}, h("tr", {}, h("th", {}, "Id"), h("th", {}, "Kind"), h("th", {}, "Category"), h("th", {}, "Requirement"), h("th", {}, "Version"))),
    h("tbody", {}, ...state.run.requirements.map((r) => {
      const [label, tone] = kinds[r.kind] || [r.kind, ""];
      return h("tr", {}, h("td", { class: "mono" }, r.id), h("td", {}, badge(label, tone)),
        h("td", {}, r.category), h("td", {}, r.text), h("td", { class: "num" }, r.version));
    })));
}

function renderScenario(s, compact) {
  const block = (title, outcome) => h("div", { class: "scenario" },
    h("div", { class: "muted" }, title),
    h("div", { class: "big" }, outcome.qualified.length, h("span", { class: "muted", style: "font-size:13px;font-weight:500" }, " qualified")),
    h("div", { class: "mono" }, outcome.qualified.join(", ") || "nobody"),
    h("div", { class: "muted", style: "margin-top:4px" }, `${outcome.provisional.length} provisional`));
  return h("div", {},
    compact ? null : h("p", {}, s.summary),
    compact ? null : h("p", { class: "muted" }, `Decision: ${s.decision}`),
    h("div", { class: "scenarios" },
      block(`A: '${s.requirement}' as a must-have`, s.strict),
      block(`B: '${s.requirement}' as a preference`, s.relaxed)),
    s.trade_offs.length ? h("table", {},
      h("thead", {}, h("tr", {}, h("th", {}, "Gains in B"), h("th", {}, "Gives up"), h("th", {}, "Why"))),
      h("tbody", {}, ...s.trade_offs.map((t) => h("tr", {},
        h("td", { class: "mono" }, t.profile_id), h("td", {}, t.gives_up),
        h("td", {}, [t.verdict, t.reason].filter(Boolean).join(", ").replaceAll("_", " ")))))) : null);
}

function renderFeedback() {
  const items = state.results ? state.results.feedback : [];
  if (!items.length) return h("p", { class: "muted" }, "No feedback given yet. Use the box above, under Review the draft.");
  return h("div", { class: "cands" }, ...items.map((f) => h("div", { class: "cand" },
    h("div", { class: "row" }, h("strong", {}, `"${f.text}"`), badge(`read by ${f.read_by}`, "accent")),
    h("ul", { class: "evidence" }, ...f.effects.map((e) => h("li", {},
      h("span", { class: "req" }, e.kind.replaceAll("_", " ")), " ",
      h("span", { class: "mono" }, e.profile_id || e.requirement_id || e.term || ""),
      e.reason ? h("div", { class: "src" }, e.reason) : null))))));
}

function renderTrace() {
  if (!state.trace.length) return h("p", { class: "muted" }, "No steps yet.");
  const rows = [];
  for (const step of state.trace) {
    const call = step.llm_call;
    const open = state.openSteps.has(step.seq);
    rows.push(h("tr", { class: "clickable", onclick: () => {
      if (open) state.openSteps.delete(step.seq); else state.openSteps.add(step.seq);
      render();
    } },
    h("td", { class: "num" }, step.seq),
    h("td", {}, step.action, step.strategy ? h("div", { class: "src" }, step.strategy) : null),
    h("td", {}, step.decision || "", step.error ? h("div", { class: "badge bad" }, step.error) : null),
    h("td", { class: "num" }, call ? (call.tokens_in + call.tokens_out).toLocaleString() : ""),
    h("td", { class: "num" }, call ? money(call.cost_usd) : ""),
    h("td", { class: "num" }, `${step.latency_ms} ms`)));
    if (open) {
      rows.push(h("tr", {}, h("td", { colspan: 6 },
        h("div", { class: "muted" }, "Input"), h("pre", { class: "json" }, JSON.stringify(step.input, null, 2)),
        h("div", { class: "muted" }, "Output"), h("pre", { class: "json" }, JSON.stringify(step.output, null, 2)))));
    }
  }
  const totals = state.trace.reduce((t, s) => {
    if (s.llm_call) { t.calls += 1; t.cost += s.llm_call.cost_usd; }
    return t;
  }, { calls: 0, cost: 0 });
  return h("div", {},
    h("p", { class: "muted" }, `${state.trace.length} steps, ${plural(totals.calls, "LLM call")}, ${money(totals.cost)}. Click a step to see its input and output.`),
    h("table", {},
      h("thead", {}, h("tr", {}, h("th", {}, "#"), h("th", {}, "Action"), h("th", {}, "Decision"), h("th", {}, "Tokens"), h("th", {}, "Cost"), h("th", {}, "Time"))),
      h("tbody", {}, ...rows)));
}

// ---------- start ----------

async function init() {
  $("start").addEventListener("click", startRun);
  $("brief").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) startRun();
  });
  renderRunList();
  try {
    const config = await api("GET", "/console/config");
    const host = config.hosts ? ` via ${config.hosts}` : "";
    $("model-badge").textContent = `${config.mode} · ${config.model}${host}`;
    $("model-badge").className = `badge ${config.mode === "live" ? "good" : "warn"}`;
  } catch {
    $("model-badge").textContent = "settings unavailable";
  }
  try {
    state.samples = await api("GET", "/console/sample-briefs");
    $("samples").replaceChildren(...state.samples.map((s) => h("button", {
      class: "chip",
      title: s.text,
      onclick: () => { $("brief").value = s.text; state.sampleId = s.id; },
    }, `${s.id} · ${s.type}`)));
  } catch { /* samples are optional */ }
}

init();
