"""Measures retrieval against the reference labels and writes reports/retrieval.md.

    uv run python -m tools.evaluation.measure_retrieval [--split tune|holdout]

For each brief it compares three search modes (keyword, semantic, hybrid) and three ways of
writing the query:
- ``brief``: the raw brief text, i.e. before the agent has understood anything;
- ``must-haves``: the reference must-have texts, close to what the agent searches with
  once it has parsed the brief (P8);
- ``must-haves + aliases``: the same, with synonym expansion (strategy S1).

Relevant = labelled grade >= 1 (fits and provisional): retrieval must not lose a candidate
who might qualify. nDCG uses the grade as graded relevance. Only labels of the chosen split
are used; the holdout stays untouched until the final evaluation.

It also compares the exact (flat) and approximate (HNSW) vector indexes: how often HNSW
returns the same top 20, and how long a query takes.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hiresense.data_loading import BriefLoader, ProfileLoader
from hiresense.evaluation import (
    LabelSplit,
    ReferenceRequirements,
    ndcg_at_k,
    read_reference_labels,
    recall_at_k,
)
from hiresense.retrieval import (
    ProfileSearchIndex,
    QueryExpander,
    SearchMode,
    SearchQuery,
    SearchTokenizer,
    create_embedder,
)
from hiresense.settings import Settings, VectorIndexKind

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_FILE = PROJECT_ROOT / "reports" / "retrieval.md"
CUTOFFS = (10, 20, 50)
TIMING_REPEATS = 20


@dataclass(frozen=True, slots=True)
class QueryVariant:
    name: str
    query: SearchQuery
    expand_terms: bool


@dataclass(frozen=True, slots=True)
class Result:
    brief_id: str
    variant: str
    mode: SearchMode
    recall: dict[int, float | None]
    ndcg_10: float | None


def query_variants(brief_text: str, must_have_texts: Sequence[str]) -> list[QueryVariant]:
    must_haves = SearchQuery(tuple(must_have_texts))
    return [
        QueryVariant("brief", SearchQuery.from_text(brief_text), expand_terms=False),
        QueryVariant("must-haves", must_haves, expand_terms=False),
        QueryVariant("must-haves + aliases", must_haves, expand_terms=True),
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--split", choices=[s.value for s in LabelSplit], default="tune")
    args = parser.parse_args(argv)
    split = LabelSplit(args.split)

    settings = Settings()
    tokenizer = SearchTokenizer.from_yaml_file(settings.config_dir / "search_vocabulary.yaml")
    expander = QueryExpander.from_yaml_file(settings.config_dir / "skill_aliases.yaml", tokenizer)
    embedder = create_embedder(settings.embedding_model, settings.embedding_cache_dir, tokenizer)
    profiles = ProfileLoader().load_file(settings.data_dir / "profiles.json").profiles
    briefs = {
        brief.id: brief for brief in BriefLoader().load_file(settings.data_dir / "briefs.json")
    }
    requirements = ReferenceRequirements.from_yaml_file(
        PROJECT_ROOT / "labels" / "reference_requirements.yaml"
    )
    labels = [
        label
        for label in read_reference_labels(PROJECT_ROOT / "labels" / "labels.jsonl")
        if label.split is split
    ]

    indexes: dict[VectorIndexKind, ProfileSearchIndex] = {}
    for kind in VectorIndexKind:
        index = ProfileSearchIndex(tokenizer, embedder, kind, expander)
        started = time.perf_counter()
        index.build(profiles)
        print(
            f"built {kind.value} index: {index.unit_count} units in "
            f"{time.perf_counter() - started:.1f}s ({embedder.name})"
        )
        indexes[kind] = index
    flat = indexes[VectorIndexKind.FLAT]

    results: list[Result] = []
    for brief_id in requirements.brief_ids:
        brief_labels = [label for label in labels if label.brief_id == brief_id]
        relevant = {label.profile_id for label in brief_labels if label.grade >= 1}
        gains = {label.profile_id: float(label.grade) for label in brief_labels}
        must_have_texts = [r.text for r in requirements.brief(brief_id).must_haves]
        for variant in query_variants(briefs[brief_id].text, must_have_texts):
            for mode in SearchMode:
                ranked = [
                    hit.profile_id
                    for hit in flat.search(
                        variant.query, max(CUTOFFS), mode, expand_terms=variant.expand_terms
                    )
                ]
                results.append(
                    Result(
                        brief_id,
                        variant.name,
                        mode,
                        {k: recall_at_k(ranked, relevant, k) for k in CUTOFFS},
                        ndcg_at_k(ranked, gains, 10),
                    )
                )

    report = render(results, split, labels, flat, compare_indexes(indexes, requirements))
    REPORT_FILE.parent.mkdir(exist_ok=True)
    REPORT_FILE.write_text(report, encoding="utf-8")
    print(report)


def compare_indexes(
    indexes: dict[VectorIndexKind, ProfileSearchIndex], requirements: ReferenceRequirements
) -> list[str]:
    """Top-20 agreement of HNSW with exact search, and median query time per index."""
    queries = [
        SearchQuery(tuple(r.text for r in requirements.brief(b).must_haves))
        for b in requirements.brief_ids
    ]
    flat = indexes[VectorIndexKind.FLAT]
    hnsw = indexes[VectorIndexKind.HNSW]
    overlaps = []
    for query in queries:
        exact = {h.profile_id for h in flat.search(query, 20, SearchMode.SEMANTIC)}
        approx = {h.profile_id for h in hnsw.search(query, 20, SearchMode.SEMANTIC)}
        overlaps.append(len(exact & approx) / len(exact) if exact else 1.0)
    lines = [
        "| Index | Top-20 agreement with exact search | Median hybrid query time |",
        "|---|---|---|",
    ]
    for kind, index in indexes.items():
        timings = []
        for _ in range(TIMING_REPEATS):
            for query in queries:
                started = time.perf_counter()
                index.search(query, 20, SearchMode.HYBRID)
                timings.append(time.perf_counter() - started)
        agreement = (
            "1.00 (by definition)"
            if kind is VectorIndexKind.FLAT
            else (f"{statistics.mean(overlaps):.2f}")
        )
        lines.append(f"| {kind.value} | {agreement} | {statistics.median(timings) * 1000:.1f} ms |")
    return lines


def render(
    results: Sequence[Result],
    split: LabelSplit,
    labels: Sequence[object],
    index: ProfileSearchIndex,
    index_comparison: Sequence[str],
) -> str:
    lines = [
        "# Retrieval measurement",
        "",
        "Generated by `tools/evaluation/measure_retrieval.py`.",
        "",
        f"- Labels: **{split.value}** split only ({len(labels)} labels). "
        "Relevant = grade >= 1 (fits and provisional).",
        f"- Embeddings: `{index.embedder_name}`; {index.unit_count} evidence units "
        "(sentences and short fields) from 250 profiles.",
        "- Unlabelled profiles count as not relevant, so precision-style numbers are lower "
        "bounds; recall is exact with respect to the labels.",
        f"- Sparse profiles (too little text to search, routed to provisional review by the "
        f"agent instead): {len(index.sparse_profile_ids)} — "
        f"{', '.join(index.sparse_profile_ids) or 'none'}. They are not added to the "
        "rankings below, so a relevant sparse profile counts as a miss here.",
        "",
        "## Mean over briefs",
        "",
        "| Query | Mode | Recall@10 | Recall@20 | Recall@50 | nDCG@10 |",
        "|---|---|---|---|---|---|",
    ]
    variants = list(dict.fromkeys(r.variant for r in results))
    for variant in variants:
        for mode in SearchMode:
            subset = [r for r in results if r.variant == variant and r.mode is mode]
            lines.append(
                f"| {variant} | {mode.value} | "
                + " | ".join(_mean([r.recall[k] for r in subset]) for k in CUTOFFS)
                + f" | {_mean([r.ndcg_10 for r in subset])} |"
            )
    lines += [
        "",
        "## Recall@20 per brief (must-haves + aliases)",
        "",
        "| Brief | Keyword | Semantic | Hybrid |",
        "|---|---|---|---|",
    ]
    for brief_id in dict.fromkeys(r.brief_id for r in results):
        cells = [
            _format(
                next(
                    r.recall[20]
                    for r in results
                    if r.brief_id == brief_id and r.variant == variants[-1] and r.mode is mode
                )
            )
            for mode in SearchMode
        ]
        lines.append(f"| {brief_id} | " + " | ".join(cells) + " |")
    lines += ["", "## Exact vs approximate vector index", "", *index_comparison, ""]
    return "\n".join(lines)


def _mean(values: Sequence[float | None]) -> str:
    present = [v for v in values if v is not None]
    return _format(statistics.mean(present) if present else None)


def _format(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


if __name__ == "__main__":
    main()
