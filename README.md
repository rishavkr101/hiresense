# HireSense

An agentic shortlisting service. A recruiter describes a role in plain words. HireSense
asks questions when the brief is unclear, searches candidate profiles, judges every
must-have against evidence quoted word for word from the profile, adapts its search when
results are thin, and recommends a shortlist **that is saved only after the recruiter
approves it**.

- **The agent reaches candidate data only through an MCP server.** The server itself
  refuses to save a shortlist without the recruiter's single-use approval token.
- **Verdicts are made by code, not by the LLM.** The LLM reads the brief, chooses the next
  search move, checks skills described in other words, writes rationales and reads
  feedback. It can never exclude a candidate.
- **Every step is traced,** with its decision, tokens, cost and latency. Every "met"
  cites its exact source.

**Measured on held-out labels** against an LLM-first baseline (both live on
`gpt-oss-120b` served by Groq, [`reports/evaluation.md`](reports/evaluation.md)):

| | Baseline | HireSense |
|---|---|---|
| Good candidates found and judged qualified | 60% | **90%** |
| Shortlisted candidates who are good | 72% | **100%** |
| "Met" verdicts backed by an exact quote | 64% | **100%** |
| Cost per run | $0.0151 | **$0.0088 (42% less)** |

How it is built and why: [`ENGINEERING_NOTE.md`](ENGINEERING_NOTE.md). Each design
decision is recorded with its reason in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Quick start (a few minutes, no credentials)

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if needed.

```bash
uv sync                                  # install
uv run pytest                            # the test suite
uv run python -m tools.run_all_briefs    # the agent on all five briefs, no LLM calls
```

This runs in **mock mode**: every LLM task falls back to a rule-based version, so the
whole flow works offline with no key. Two small local models (an embedding model and a
cross-encoder, about 170 MB together) are downloaded once on first use. Add `--hashing` to
skip the download.

**To replay the recorded live runs with no key:**

```bash
uv run python -m tools.generate_final_outputs --replay --output-dir /tmp/replayed
```

## Recruiter console (local web UI)

```bash
uv run python ui/serve.py --open         # http://127.0.0.1:8000
```

Act as the recruiter: write or pick a brief, answer questions, decide on proposed changes,
give feedback, approve, and inspect the evidence and trace. It uses the LLM settings in
`.env`, and runs in mock mode with no key when there is none. See [`ui/README.md`](ui/README.md).

## Running live

Copy `.env.example` to `.env`, set `LLM_MODE=live`, and choose a provider:

| Provider | Settings |
|---|---|
| Any OpenAI-compatible API. Tested: gpt-oss-120b served by Groq, through OpenRouter | `LLM_PROVIDER=openai_compatible`, `LLM_BASE_URL=https://openrouter.ai/api/v1`, `LLM_MODEL=openai/gpt-oss-120b`, `LLM_PROVIDER_ORDER=Groq`, `LLM_API_KEY=...` |
| Anthropic | `LLM_PROVIDER=anthropic`, `LLM_MODEL=claude-haiku-5-5` (or another Claude model), `LLM_API_KEY=...` |

Every model must have a price in `config/prices.yaml`. The gateway prices every call and
refuses one that could break the run's budget (`MAX_TOKENS_PER_RUN`,
`MAX_COST_USD_PER_RUN`).

| `LLM_MODE` | What happens | Needs |
|---|---|---|
| `mock` | No LLM: rule-based fallbacks | nothing |
| `replay` | Recorded replies only | nothing |
| `live` | The provider, with replies recorded | `LLM_API_KEY` |

## What to look at

| | Where |
|---|---|
| One live run per brief, each showing a required behaviour (clarifying, adapting, the hard-to-fill trade-off, feedback, failure recovery) | [`outputs/`](outputs/README.md) |
| Baseline vs HireSense on the held-out labels: quality, cost, latency, safety | [`reports/evaluation.md`](reports/evaluation.md) |
| Briefs the system had never seen, run once | [`reports/unseen_briefs.md`](reports/unseen_briefs.md) |
| The dataset and how it was made | [`data/DATASET.md`](data/DATASET.md) |
| The answer key: rubric, labels, how they were made | [`labels/`](labels/LABELLING_NOTES.md) |

## HTTP API

```bash
uv run python -m hiresense.api           # http://127.0.0.1:8000, interactive docs at /docs
```

| Method and path | What it does |
|---|---|
| `POST /runs` | Start a run from `{"brief_text": ...}`. It works until the run pauses for the recruiter. |
| `GET /runs/{id}` | Status, requirements, open questions or proposal, cost, allowed next actions |
| `POST /runs/{id}/clarify` | Answer the clarifying questions |
| `POST /runs/{id}/requirements/approve` | Approve or decline a proposed must-have change |
| `POST /runs/{id}/refine` | Feedback on the draft, e.g. `{"feedback": "Drop P0042, prefer fintech"}` |
| `POST /runs/{id}/approve` | Approve the draft; it is saved through the MCP server |
| `POST /runs/{id}/reject` | Reject the draft, with a reason |
| `GET /runs/{id}/results` | The shortlist and provisional list with quoted evidence and rationales, the scenario comparison, and the feedback given |
| `GET /runs/{id}/trace` | Every step, as JSON or JSONL (`?format=jsonl`) |

Every write accepts an `Idempotency-Key` header. A repeated request returns the first
response instead of running again.

## MCP server

The three tools (`search_profiles`, `read_profile`, `save_shortlist`) are served over
stdio:

```bash
uv run python -m hiresense.mcp_server
uv run python -m tools.mcp_client_demo   # an independent client: the tools and the approval gate
```

## Reproducing the results

```bash
uv run python -m tools.evaluation.evaluate_systems --live    # baseline vs HireSense
uv run python -m tools.evaluation.check_unseen_briefs --live # unseen briefs
uv run python -m tools.generate_final_outputs --live         # outputs/ and recordings/llm/
uv run python -m tools.evaluation.measure_evidence_scorer    # rules vs keyword baseline (tune labels)
uv run python -m tools.dataset_generation.build_dataset      # rebuild data/ (deterministic)
```

## Layout

```
config/                  data, not code: cities, skill vocabulary, evidence words, prices
src/hiresense/
  api/                   HTTP API (FastAPI)
  shortlist_agent/       the agent: a saved state machine; strategy ladder, planner,
                         second-opinion routing, feedback, scenario comparison
  brief_parsing/         brief -> requirements (LLM task, with a rule-based fallback)
  evidence_scoring/      met / not met / unknown per must-have, with an exact quote
  second_opinion/        the LLM's check of skills described in other words
  ranking/               cross-encoder ordering
  retrieval/             hybrid search: BM25 + embeddings
  llm/                   the gateway: providers, prices, budget, repair, fallback, recordings
  mcp_server/            the profile tools over MCP
  mcp_client/            the agent's MCP client: timeouts, retries, tracing
  profile_tools/         search, read, save: the only operations on candidate data
  storage/               SQLite repositories (the only SQL)
  tracing/               the step-by-step trace
  safety/                detecting instructions hidden in profiles
  models/                data models and their validation
  profile_normalization/ cities, dated job history, data-quality flags
  settings.py            typed settings; container.py wires everything
tools/                   dataset generation, labelling, evaluation, demos
ui/                      the local recruiter console (serve.py + static page)
tests/                   unit and integration tests
```

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```
