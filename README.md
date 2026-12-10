# HireSense

An agentic AI shortlist service. Give it a hiring brief; it searches candidate profiles,
judges each must-have against evidence quoted from the profile, and recommends a shortlist
**for human approval**.

> Work in progress: being built in phases. Done so far: project setup, dataset, answer key,
> retrieval, evidence scorer, cross-encoder reranker, storage and run trace, LLM gateway
> (brief parsing and second opinion), MCP server with an approval-gated save, an
> independent MCP client, the agent loop (search, adapt, propose a must-have change for
> approval when a brief is hard to fill, assess, draft a shortlist for approval), and the
> HTTP API.

## Setup (no credentials needed)

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 automatically if missing.

```bash
uv sync          # create .venv and install dependencies
uv run pytest    # run the test suite
```

Runs and their traces are kept in a SQLite file (`.data/hiresense.db`, created on first
use; no database server needed).

By default the service runs in **mock mode** (`LLM_MODE=mock`) and makes no LLM calls.
Two small local models run on CPU with no API key: an embedding model for semantic search
(all-MiniLM-L6-v2, ~90 MB) and a cross-encoder for reranking (ms-marco-MiniLM-L-6-v2,
~80 MB). Both are downloaded once into `.cache/models` on first use. If one can't be
downloaded, the system falls back (a built-in offline embedder; retrieval order instead of
reranking) and logs it. Tests never download them.

LLM modes (`LLM_MODE`):

| Mode | What happens | Needs |
|---|---|---|
| `mock` (default) | No LLM: rule-based fallbacks for every LLM task | nothing |
| `replay` | Recorded model replies only, from `LLM_CACHE_DIR` | nothing |
| `live` | Recorded replies first, then the provider | `LLM_API_KEY` |

To go live, copy `.env.example` to `.env` and set `LLM_MODE=live` and `LLM_API_KEY`. The
provider is switchable: `LLM_PROVIDER=anthropic` (default) or `openai_compatible` with
`LLM_BASE_URL` (Groq, OpenAI...). Every model used must have a price in
`config/prices.yaml`.

## MCP server and an independent client

Candidate data is reached only through three MCP tools: `search_profiles`, `read_profile`
and `save_shortlist`. Saving is refused unless it carries the recruiter's approval token
for exactly that shortlist; the check is inside the server.

```bash
uv run python -m hiresense.mcp_server              # serve the tools over stdio
uv run python -m tools.mcp_client_demo             # independent client: list, search, read,
                                                   # and the approval gate in action
uv run python -m tools.mcp_client_demo --hashing   # the same, without the embedding model
```

Any MCP client can launch the server with the command `uv run python -m hiresense.mcp_server`
from the repository folder.

## HTTP API

```bash
uv run python -m hiresense.api                     # http://127.0.0.1:8000, docs at /docs
```

| Method and path | What it does |
|---|---|
| `POST /runs` | Start a run from `{"brief_text": ..., "brief_id": ...}`; works until the run pauses |
| `GET /runs/{id}` | Status, requirements, open questions or proposal, cost, next actions |
| `POST /runs/{id}/clarify` | Answer the clarifying questions; the run continues |
| `POST /runs/{id}/requirements/approve` | `{"approve": true}` or `false` for a proposed must-have change |
| `POST /runs/{id}/refine` | Feedback on the draft, e.g. `{"feedback": "Reject P0042, Kafka too shallow"}`; re-ranks |
| `POST /runs/{id}/approve` | Approve the draft; it is saved through the MCP profile server |
| `POST /runs/{id}/reject` | Reject the draft with `{"reason": ...}` |
| `GET /runs/{id}/results` | Shortlist and provisional list, with evidence and rationales; the scenario comparison and the feedback given |
| `GET /runs/{id}/trace` | Every step, as JSON or JSONL (`?format=jsonl`) |

Every write accepts an `Idempotency-Key` header: repeating a request returns the first
response (header `Idempotent-Replayed: true`) instead of running it again.

```bash
curl -X POST localhost:8000/runs -H 'Content-Type: application/json' \
     -H 'Idempotency-Key: b5-1' -d '{"brief_text": "Site Reliability Engineer, Chennai, 3+ years..."}'
curl -X POST localhost:8000/runs/RUN_ID/approve
```

## The agent on all five briefs

```bash
uv run python -m tools.run_all_briefs             # mock mode: no LLM calls, no credentials
uv run python -m tools.run_all_briefs --hashing   # the same, without the embedding model
uv run python -m tools.run_all_briefs --live      # the LLM settings in .env (costs money)
```

It starts the MCP server as its own process, runs each brief until it pauses for the
recruiter, answers B2's clarifying questions with the scripted answers, approves B4's
proposed must-have change (`--decline-changes` declines it), and prints each run's
strategy changes, stop reason, shortlist and provisional list, next to the answer key's
grades. For B4 it also prints the scenario comparison: who qualifies with "published
research" as a must-have and as a preference, and what each extra candidate gives up.

Scripted recruiter feedback re-ranks a draft (`{first}` is the first shortlisted id):

```bash
uv run python -m tools.run_all_briefs --brief B1 \
    --feedback "B1=Reject {first}, Kafka too shallow. Prefer product companies."
```

### Recruiter feedback is not model learning

Feedback changes **this run's state only**: who is dropped or demoted, how much each
preference counts, one extra search, or a proposed must-have change (which still needs
approval). It is stored with its effect (`feedback` table, the trace's `apply_feedback`
step). No model or weight is updated, and a new run of the same brief starts without it.
Learning from feedback would be a separate, deliberate step: adding it to the labels and
re-checking the rules and thresholds offline, measured on the holdout before release.

## Development checks

```bash
uv run ruff check .      # lint
uv run ruff format .     # format
uv run mypy              # strict type check
```

## Layout

```
config/                     data-driven settings: cities, search and skill vocabulary, evidence
                            words, injection patterns
docs/DECISIONS.md           design decisions and their reasons
data/                       profiles, briefs, generation manifest; see data/DATASET.md
labels/                     the answer key: rubric, 160 labels, tune/holdout split;
                            see labels/LABELLING_NOTES.md
src/hiresense/
  settings.py               typed settings from environment variables (the only place env is read)
  container.py              the one place that builds and wires all components
  clock.py                  the current time, replaceable in tests
  models/                   core data models and their validation rules
  data_loading/             reading profiles.json and briefs.json, tolerating messy records
  profile_normalization/    canonical city, dated job history, data-quality flags
  retrieval/                hybrid search: BM25 keyword + embedding search, fused (RRF)
  evidence_scoring/         met / not met / unknown per must-have, with an exact quote and the
                            reason for any "not met": the rubric as code (no LLM, no weights)
  ranking/                  cross-encoder: orders candidates and second-opinion cases by meaning
  llm/                      the LLM gateway: provider adapters, prices, recorded replies, repair,
                            budget check, fallback
  brief_parsing/            brief -> requirements (LLM task, and a rule-based parser as fallback)
  second_opinion/           the LLM's check of "not found" must-haves (can only raise a verdict)
  profile_tools/            search, read, save: the only operations on candidate data
  mcp_server/               those three as MCP tools (python -m hiresense.mcp_server, stdio)
  mcp_client/               the agent's MCP client: timeout, retries, one trace step per call
  shortlist_agent/          the agent: a saved state machine; strategy ladder, stopping rules,
                            the LLM planner choosing from the rules' menu, must-have changes
                            for approval, second-opinion routing, the lists and rationales
  api/                      the HTTP API (FastAPI): python -m hiresense.api
  storage/                  SQLite: runs, requirements, verdicts, approvals, shortlists,
                            idempotency keys (the only SQL)
  tracing/                  recording each agent step (tokens, cost, latency), JSONL export
  safety/                   detecting instructions hidden in profile text
  evaluation/               the answer key's models and checks, ranking metrics
tools/dataset_generation/   builds data/ (a development tool, not part of the service)
tools/labelling/            selects profiles to label, checks and splits labels
tools/evaluation/           measurements against the answer key, written to reports/
tools/run_all_briefs.py     the agent on all five briefs
tools/mcp_client_demo.py    an independent MCP client: the tools and the approval gate
tests/
  unit/                     fast tests, one behaviour each
  integration/              checks across modules, e.g. the committed dataset
```

Regenerate the dataset (deterministic):

```bash
uv run python -m tools.dataset_generation.build_dataset
```

Rebuild the labelling selection, then check and split labels written by the labeller
(see `labels/LABELLING_NOTES.md` for the full process):

```bash
uv run python -m tools.labelling.select_profiles --packet-dir PACKET_DIR
uv run python -m tools.labelling.finalize_labels --packet-dir PACKET_DIR
uv run python -m tools.labelling.compare_with_manifest
```

Measure retrieval against the tune labels (writes `reports/retrieval.md`):

```bash
uv run python -m tools.evaluation.measure_retrieval
```

Measure the evidence scorer against the keyword baseline, and the cross-encoder reranker
(write `reports/evidence_scorer.md` and `reports/reranker.md`):

```bash
uv run python -m tools.evaluation.measure_evidence_scorer
uv run python -m tools.evaluation.measure_reranker
```

Label profiles added in a later dataset revision, without touching existing labels:

```bash
uv run python -m tools.labelling.label_additions prepare --packet-dir PACKET_DIR
uv run python -m tools.labelling.label_additions finalize --packet-dir PACKET_DIR
```
