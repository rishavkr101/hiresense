# HireSense

An agentic AI shortlist service. Give it a hiring brief; it searches candidate profiles,
judges each must-have against evidence quoted from the profile, and recommends a shortlist
**for human approval**.

> Work in progress: being built in phases. Done so far: project setup, dataset, answer key,
> retrieval.

## Setup (no credentials needed)

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 automatically if missing.

```bash
uv sync          # create .venv and install dependencies
uv run pytest    # run the test suite
```

By default the service runs in **mock mode** (`LLM_MODE=mock`) and makes no LLM calls.
Semantic search uses a small local embedding model (all-MiniLM-L6-v2, ~90 MB), downloaded
once into `.cache/embeddings` on first use; if it can't be downloaded, a built-in offline
fallback is used and logged. Tests never download it.
To use a live model, copy `.env.example` to `.env` and set `LLM_MODE=live` and `LLM_API_KEY`.

## Development checks

```bash
uv run ruff check .      # lint
uv run ruff format .     # format
uv run mypy              # strict type check
```

## Layout

```
config/                     data-driven settings: city spellings, search vocabulary, skill aliases
docs/DECISIONS.md           design decisions and their reasons
data/                       profiles, briefs, generation manifest; see data/DATASET.md
labels/                     the answer key: rubric, 150 labels, tune/holdout split;
                            see labels/LABELLING_NOTES.md
src/hiresense/
  settings.py               typed settings from environment variables (the only place env is read)
  models/                   core data models and their validation rules
  data_loading/             reading profiles.json and briefs.json, tolerating messy records
  profile_normalization/    canonical city, dated job history, data-quality flags
  retrieval/                hybrid search: BM25 keyword + embedding search, fused (RRF)
  evaluation/               the answer key's models and checks, ranking metrics
tools/dataset_generation/   builds data/ (a development tool, not part of the service)
tools/labelling/            selects profiles to label, checks and splits labels
tools/evaluation/           measurements against the answer key, written to reports/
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
