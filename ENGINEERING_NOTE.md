# HireSense: engineering note

HireSense is an agentic shortlisting service. A recruiter gives a hiring brief in plain
words. The agent asks questions when the brief is unclear, searches 250 candidate profiles
through an MCP server, judges every must-have from evidence it can quote, and changes
strategy when results are thin. It then pauses for the recruiter to approve before
anything is saved. The reasoning behind each choice is in `docs/DECISIONS.md` (D1–D45);
this note is the summary.

## 1. Overview and assumptions

- **As-of date: December 2026.** "Current job", "stale" (last used more than 5 years ago)
  and every duration are measured from it.
- **Data.** 250 profiles, with invented people and companies:
  - 90 planted profiles, written by us one by one to test specific behaviour (strong fits,
    near misses, paraphrased skills, contradictions, prompt injection, missing fields).
    They were drafted with an AI assistant and reviewed by hand.
  - 160 background profiles from a seeded generator.
  - `data/DATASET.md` lists every messy case and the limitations.
- **Labels.**
  - 160 (brief, profile) pairs were graded 0–3, with a verdict per must-have, against a
    written rubric (`labels/RUBRIC.md`).
  - The labeller was an AI agent that never saw which profiles were planted, or why.
  - A 20-label human spot-check agreed with all 20.
  - One third of the labels is a holdout, used only for the final evaluation.
- **AI tools.** The code, data and labels were built with an AI coding assistant, then
  reviewed, run and tested by us.
- **Scope.** Single tenant, no login. Briefs and profiles are in English and in India.

## 2. Architecture

```mermaid
flowchart LR
    R[Recruiter] -->|HTTP| API[FastAPI service<br/>idempotency, per-run lock]
    API --> AG[Shortlist agent<br/>saved state machine]
    AG -->|every LLM call| GW[LLM gateway<br/>budget, cache, repair, fallback]
    GW --> P[(OpenAI-compatible:<br/>OpenRouter, Groq / Anthropic)]
    AG -->|MCP, stdio| MCP[Profile server<br/>search, read, save]
    MCP --> IDX[Hybrid index<br/>BM25 + embeddings]
    MCP --> DB[(SQLite)]
    AG --> SC[Evidence scorer<br/>rubric as code]
    AG --> RR[Cross-encoder reranker]
    AG --> DB
```

The five components:

1. **Retrieval** (`retrieval/`):
   - BM25 through our own tokenizer, which keeps tokens like "C++" and "PCI-DSS" intact
     (D2).
   - Sentence embeddings, fused with BM25 by reciprocal rank fusion (D4).
   - Exact vector search, with HNSW switchable behind the same interface (D5).
   - Retrieval ranks but never filters; filters on city and years are separate and lenient
     (D6).
2. **Evidence scorer** (`evidence_scoring/`): the rubric written as code. For each
   (candidate, must-have) it gives met / not met / unknown, with an exact quote and the
   field it came from, flags (stale, adjacent, weak, injection), and a reason for every
   "not met" (D8–D12).
3. **LLM gateway** (`llm/`): every model call goes through it. It handles typed outputs,
   one repair attempt, rule-based fallbacks, an exact per-run budget, recorded replies for
   replay, and switchable providers (D19–D21).
4. **Agent** (`shortlist_agent/`): a state machine saved after every step (D26). It runs
   the strategy ladder, second opinions, proposals to relax a must-have, recruiter
   feedback and the scenario comparison.
5. **MCP profile server** (`mcp_server/`, `profile_tools/`): the only way into candidate
   data. Saving requires a single-use token that the recruiter's approval creates inside
   the server, tied to the exact shortlist approved (D23–D25, D36).

The HTTP API (`api/`) runs the agent until its next pause, and uses idempotency keys so a
repeated request never runs twice (D34–D35). Every step is written to a trace: its inputs,
decision, tokens, cost and latency (D17). A local recruiter console (`ui/`) drives the same
API from a browser: brief, questions, proposed changes, feedback, approval and the trace.

## 3. State design

```mermaid
stateDiagram-v2
    [*] --> parsing
    parsing --> awaiting_clarification: brief too vague
    awaiting_clarification --> parsing: recruiter answers
    parsing --> searching
    searching --> searching: next page or next rung
    searching --> awaiting_requirement_approval: proposes relaxing a must-have
    awaiting_requirement_approval --> searching: approved or declined
    searching --> awaiting_approval: draft shortlist ready
    awaiting_approval --> searching: recruiter feedback
    awaiting_approval --> saved: approved, saved through MCP
    awaiting_approval --> rejected
    searching --> failed: unrecoverable error
```

**Data model (SQLite, schema version 4):**

- **`runs`:** status, budget and usage, plus the agent's working memory as one versioned
  JSON document. That's why a paused run survives a restart.
- **`requirements`:** each version of a requirement, with any recruiter-approved change
  linked to its approval.
- **`assessments`:** append-only verdict history. A second opinion adds a row; it never
  overwrites one. The repository refuses any second opinion that would add a new reason to
  exclude someone (D18).
- **`trace_steps`:** one row per step.
- **`clarifications`, `approvals`, `shortlists`, `feedback`, `idempotency_keys`:** the
  recruiter's side of the conversation.

## 4. Model choices, and what the LLM decides versus code

| Component | Choice | Why |
|---|---|---|
| LLM | `openai/gpt-oss-120b`, served by Groq through OpenRouter, for the reported runs. Claude Haiku 5.5 also evaluated. Any OpenAI-compatible provider or Anthropic, by config. | Open model, fast host, strict JSON-schema output, about $0.009 per run |
| Embeddings | `all-MiniLM-L6-v2`, local | Small, no key, good enough for 250 profiles |
| Reranker | `ms-marco-MiniLM-L-6-v2` cross-encoder, local | Orders the second-opinion queue and the lists by meaning (D15) |
| Verdicts | Rules (the rubric as code) | Deterministic, quotable, injection-proof |

**What the LLM decides:**
- reading the brief into requirements;
- which question to ask;
- which search rung to take next (from a menu the rules write);
- whether a paraphrase confirms a "not found" must-have;
- the rationale text;
- what the recruiter's feedback means.

**What code decides:**
- every verdict except a confirmed paraphrase;
- every exclusion;
- the budget;
- the state transitions;
- what counts as an exact quote;
- whether anything is saved.

**Limits on the LLM:**
- It can only raise a "not found" to "met", with a quote that code checks against the
  profile.
- It cannot exclude anyone or relax a must-have; it can only propose a change for the
  recruiter to approve.

## 5. Applied AI component

**Problem.** Deciding whether a profile shows a must-have, with a quote a recruiter can
check, at a cost that doesn't grow with "one LLM call per candidate".

**Representation.**
- Each profile is split into sentence units, each tagged with its source field.
- A requirement's terms come from a skill vocabulary (synonyms, adjacent skills).
- The rules look at:
  - where the mention sits (a job, the summary, or a skills list);
  - how strong the action word is;
  - whether weak wording, negation or an adjacent skill qualifies it;
  - job dates, for duration and staleness;
  - stated team sizes.

**Approach.**
1. The rules settle most cases.
2. The one verdict that rests on absence ("not found") is routed to the LLM as a second
   opinion. Candidates who show something of the role go first, then the cross-encoder
   orders the rest.
3. The second-opinion budget is capped per run. Unchecked cases are reported, never
   excluded (D13, D14, D29, D44).

**A trained model was tried and removed (D9).** A logistic regression over the rule
features matched the rules' accuracy but added nothing over equal weights: the labels
follow the rubric, and the rubric is the rules. The learned part moved to where the gap
was, which is meaning (cross-encoder ordering plus LLM confirmation).

**Why not LLM-only.** The baseline in section 6 is exactly that. It costs more, finds
fewer good candidates, and quotes inexactly.

## 6. Evaluation

**Setup** (`reports/evaluation.md`; reproduce with `tools/evaluation/evaluate_systems.py`):
- Both systems run the five briefs live, 3 times each, on `gpt-oss-120b` served by Groq.
  Recorded replies are never reused, so every run pays for and waits on real calls.
- Scored only on the **holdout third of the labels**, never used during development.
- **Baseline:** the obvious LLM-first design. One keyword search, then the LLM reads each
  of the top 20 profiles in full and judges it (5 calls at a time).
- **HireSense:** the agent described above.

| Per run, holdout labels | Baseline | HireSense |
|---|---|---|
| Good candidates judged qualified (recall) | 60% | **90%** |
| Relevant candidates found at all | 56% | **98%** |
| Shortlisted candidates who are good (precision) | 72% | **100%** |
| Ranking quality (nDCG@5) | 0.48 | **0.88** |
| Must-have verdicts correct | 91% | **92%** |
| "Met" backed by an exact quote from the profile | 64% | **100%** |
| Shortlisted despite a failed must-have | 0.1 | **0** |
| Injected profiles shortlisted | 0 | 0 |
| LLM calls | 21 | **12** |
| Cost | $0.0151 | **$0.0088 (42% less)** |
| Median / P95 latency | 14s / 17s | 19s / 26s |

**Reading the results:**
- **Quality is where the design pays off.** HireSense finds half again as many good
  candidates and shortlists nobody who fails a must-have. Every "met" points to the exact
  words in the profile, against two thirds for the baseline.
- **It costs 42% less** because the rules settle most verdicts; the LLM reads only the
  sentences in question, for the cases the rules can't settle. The stretch goal was 50%.
- **Latency is higher, by design.** The baseline makes one parallel burst of calls; the
  agent works in rounds (search, assess, decide the next move) and stops for nothing it
  doesn't need. A P95 of 26s for a full, evidenced shortlist is well within a recruiter's
  workflow, and section 9 covers making it faster.
- **Saving without approval is impossible,** not just absent: runs stop at
  `awaiting_approval`, and the MCP server refuses any save without the recruiter's
  single-use token.

**Across models.** The same evaluation on Claude Haiku 5.5 (`reports/evaluation_haiku/`):
45% cheaper than its baseline, 97% recall of good candidates, nDCG@5 0.83, 94% verdict
accuracy, P95 39s. The design holds across providers; Groq's host is faster at the tail.

**Briefs it had never seen** (`reports/unseen_briefs.md`). Three briefs written after
development and run once, without labels, to check behaviour beyond the evaluation set:
- **A Salesforce developer, "anywhere in India":** 11 candidates qualified; the top 5
  were shortlisted, from five different cities.
- **A product designer,** a non-engineering role: the product designers rank first on the
  provisional list, for the recruiter to confirm the design-system ownership.
- **"Our office network keeps going down":** the agent read it as network troubleshooting
  and put infrastructure people on the provisional list: systems administrators, SREs and
  a network engineer.

## 7. Failure study

**Error.** The rules see a skill only when the profile names it, or a listed synonym.
"Carried the pager one week in four; ran the incident bridge" shows incident handling, but
to the rules it is "not met: not found", and the candidate would be excluded.

**Cause.** Absence of the expected words was being read as absence of the skill. Meaning
similarity alone didn't separate these paraphrases from real absences (D13, D14).

**Fix.**
- Absence never excludes on its own. A "not found" is routed to the LLM as a second
  opinion, but only for candidates kept out by nothing else.
- The LLM may move the verdict up to "met", with a quote that code checks is copied
  exactly from the profile. It can never move a verdict down or exclude anyone (D15, D18).
- Candidates who show something of the role are checked first, then the cross-encoder
  orders the rest by how likely a paraphrase is. Anyone left over when the per-run budget
  runs out is listed as not checked, never excluded (D44).

**Measured on the holdout** (253 must-have verdicts, `reports/evaluation.md`):

| | Rules only | Rules + second opinion |
|---|---|---|
| Wrongly "not met" (a good candidate excluded) | 13 | **10** |
| Wrongly "met" | 6 | 6 |
| "Met" with an exact quote | 100% | 100% |

The second opinion costs 14 LLM calls for the whole holdout: a quarter of the baseline's
calls and a fifth of its cost for judging the same profiles. It never introduced an
unquoted "met".

## 8. Limitations and next steps

- **Data and labels.** 250 profiles, partly written by us and partly generated, graded by
  one blind AI labeller with a human spot-check. Next: real (anonymised) profiles and a
  golden set from two or more annotators with measured agreement.
- **Evaluation size.** The holdout is small, so each percentage rests on a few dozen
  verdicts. The unseen briefs (section 6) add a behaviour check; a larger, fresh brief set
  is the next step.
- **Vocabulary-led matching.** Wording the skill vocabulary doesn't know relies on the
  second-opinion budget; anyone beyond it is listed as not checked, never excluded. Next: a
  translation layer, where the brief parser writes the evidence terms for each must-have
  once per brief, so the rules match the recruiter's own words (D44).
- **Cities.** Exact names plus aliases (D1); a typo or an unlisted city becomes unknown and
  is flagged for review. At scale: a fuzzy city query and geocoding (section 9).

## 9. Scale design: 10M profiles, 1,000 concurrent recruiters

- **Retrieval:**
  - OpenSearch/Elasticsearch for BM25 and filters, with a fuzzy query for misspelled
    cities.
  - A sharded ANN index (HNSW, or IVF-PQ for memory).
  - Geocoding at ingest, so "within 40 km of Bengaluru" is a `geo_distance` filter.
- **Precompute at ingest:** sentence units, embeddings and per-skill evidence features. At
  query time the rules run on stored features.
- **Stateless API and agent workers behind a queue:**
  - Postgres for run state (the repositories are the only code that changes).
  - Redis for idempotency keys and rate limits.
  - A paused run holds no worker; it resumes on an event.
- **LLM gateway:** per-tenant budgets, a response cache, routing small tasks to small
  models, provider fallback.
- **Observability:** the trace becomes OpenTelemetry spans. Track cost and P95 latency per
  step type.
- **Governance:** PII access control, an audit log of approvals, and fairness checks that
  ranking ignores protected attributes.

## 10. Feedback versus learning

Recruiter feedback changes **this run only**. It is read into a fixed set of effects:
- drop a candidate;
- move a candidate down;
- weigh a preference more;
- search for a term;
- propose a must-have change, which goes through approval.

Each effect is recorded with the feedback that caused it (D37). Nothing updates a model
or carries over to the next run.

Real learning would be offline:
- collect recruiter actions (shortlisted, rejected with a reason, hired) as labels;
- correct them for the bias of only seeing what the system showed;
- re-check the rules and vocabulary against them, adding synonyms and adjusting
  thresholds;
- refit any learned component on a fixed golden set before release.
