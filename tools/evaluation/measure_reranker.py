"""Measures the cross-encoder reranker and writes reports/reranker.md.

    uv run python -m tools.evaluation.measure_reranker                 # tune split
    uv run python -m tools.evaluation.measure_reranker --split holdout # final, once

Two parts:

1. **Routing queue** (labelled pairs). A candidate is sent for a second opinion when every
   "not met" they have is ``not_found`` (absence, not a rule). Their ``not_found`` cases
   are queued strongest first. A case is *worth sending* when the labeller found the skill
   (met) or couldn't decide (unknown): the second opinion can only help there. Compared with
   the must-have's plain text as the query, and with a one-line definition (stand-ins in
   ``requirement_definitions.yaml``; the LLM writes these when it parses a brief).
2. **One run per brief** (production-like): retrieve the top 50 from all 250 profiles, score
   them with the rules, rerank the shortlist and provisional lists, and count the candidates
   that would be sent to the LLM. Includes the reranking time.

Needs the cross-encoder (downloaded once into MODEL_CACHE_DIR); it does not fall back.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from hiresense.container import Container
from hiresense.data_loading import ProfileLoader
from hiresense.evaluation import LabelSplit, ReferenceRequirements
from hiresense.models import Requirement, RequirementAssessment, Verdict
from hiresense.profile_normalization import NormalizedProfile
from hiresense.ranking import EvidenceReranker, create_relevance_model
from hiresense.retrieval import ProfileSearchIndex, SearchMode, SearchQuery
from hiresense.settings import LLMMode, Settings
from tools.evaluation.labelled_requirements import REQUIREMENTS_FILE, labelled_requirements

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_FILE = PROJECT_ROOT / "reports" / "reranker.md"
DEFINITIONS_FILE = Path(__file__).with_name("requirement_definitions.yaml")
RETRIEVED_PER_BRIEF = 50


@dataclass(frozen=True, slots=True)
class QueuedCase:
    profile_id: str
    requirement: Requirement
    worth_sending: bool
    strength_text: float
    strength_definition: float


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure the cross-encoder reranker.")
    parser.add_argument("--split", choices=[s.value for s in LabelSplit], default="tune")
    split = LabelSplit(parser.parse_args(argv).split)

    container = Container(Settings(llm_mode=LLMMode.MOCK))
    settings = container.settings
    model = create_relevance_model(
        settings.reranker_model, settings.model_cache_dir, allow_fallback=False
    )
    reranker = EvidenceReranker(model, container.injection_detector)
    definitions: dict[str, str] = yaml.safe_load(DEFINITIONS_FILE.read_text(encoding="utf-8"))

    queue = routing_queue(container, reranker, definitions, split)
    runs = brief_runs(container, reranker, definitions)
    report = render(queue, runs, split, settings.reranker_model)
    REPORT_FILE.parent.mkdir(exist_ok=True)
    REPORT_FILE.write_text(report, encoding="utf-8")
    print(report)


def with_definition(requirement: Requirement, definitions: dict[str, str]) -> Requirement:
    return requirement.model_copy(update={"definition": definitions.get(requirement.id)})


def sent_for_second_opinion(assessments: Sequence[RequirementAssessment]) -> bool:
    """Every "not met" is absence (not a rule), and there is at least one."""
    not_met = [a for a in assessments if a.verdict is Verdict.NOT_MET]
    return bool(not_met) and all(a.is_not_found for a in not_met)


def routing_queue(
    container: Container,
    reranker: EvidenceReranker,
    definitions: dict[str, str],
    split: LabelSplit,
) -> list[QueuedCase]:
    by_pair = defaultdict(list)
    for item in labelled_requirements(container, split):
        by_pair[item.label.key].append(item)
    queue: list[QueuedCase] = []
    for items in by_pair.values():
        assessed = [
            (item, container.evidence_scorer.assess(item.requirement, item.candidate))
            for item in items
        ]
        if not sent_for_second_opinion([a for _, a in assessed]):
            continue
        for item, assessment in assessed:
            if not assessment.is_not_found:
                continue
            defined = with_definition(item.requirement, definitions)
            queue.append(
                QueuedCase(
                    profile_id=item.candidate.id,
                    requirement=item.requirement,
                    worth_sending=item.gold.verdict is not Verdict.NOT_MET,
                    strength_text=reranker.requirement_strength(item.requirement, item.candidate)
                    or 0.0,
                    strength_definition=reranker.requirement_strength(defined, item.candidate)
                    or 0.0,
                )
            )
    return queue


@dataclass(frozen=True, slots=True)
class BriefRun:
    brief_id: str
    shortlist: int
    provisional: int
    excluded: int
    sent: int
    rerank_seconds: float


def brief_runs(
    container: Container, reranker: EvidenceReranker, definitions: dict[str, str]
) -> list[BriefRun]:
    settings = container.settings
    profiles = ProfileLoader().load_file(settings.data_dir / "profiles.json").profiles
    normalized = {p.id: container.profile_normalizer.normalize(p) for p in profiles}
    index = ProfileSearchIndex(
        container.tokenizer, container.embedder, settings.vector_index, container.query_expander
    )
    index.build(profiles)
    requirements = ReferenceRequirements.from_yaml_file(REQUIREMENTS_FILE)

    runs = []
    for brief_id in requirements.brief_ids:
        must_haves = [
            with_definition(r, definitions) for r in requirements.brief(brief_id).must_haves
        ]
        query = SearchQuery(tuple(r.text for r in must_haves))
        hits = index.search(query, RETRIEVED_PER_BRIEF, SearchMode.HYBRID)
        lists: dict[str, list[NormalizedProfile]] = defaultdict(list)
        sent = 0
        for hit in hits:
            candidate = normalized[hit.profile_id]
            assessments = container.evidence_scorer.assess_all(must_haves, candidate)
            verdicts = {a.verdict for a in assessments}
            if Verdict.NOT_MET in verdicts:
                lists["excluded"].append(candidate)
                sent += sent_for_second_opinion(assessments)
            elif Verdict.UNKNOWN in verdicts:
                lists["provisional"].append(candidate)
            else:
                lists["shortlist"].append(candidate)
        started = time.perf_counter()
        for name in ("shortlist", "provisional"):
            reranker.rerank(lists[name], must_haves)
        runs.append(
            BriefRun(
                brief_id,
                len(lists["shortlist"]),
                len(lists["provisional"]),
                len(lists["excluded"]),
                sent,
                time.perf_counter() - started,
            )
        )
    return runs


def render(
    queue: Sequence[QueuedCase], runs: Sequence[BriefRun], split: LabelSplit, model_name: str
) -> str:
    worth = sum(case.worth_sending for case in queue)
    lines = [
        "# Cross-encoder reranker measurement",
        "",
        "Generated by `tools/evaluation/measure_reranker.py`.",
        "",
        f"- Model: `{model_name}` (local, CPU). Labels: **{split.value}** split.",
        "- Verdicts come from the rules; the reranker only orders.",
        "",
        "## 1. Second-opinion queue (labelled pairs)",
        "",
        f'- Candidates sent (every "not met" is `not_found`): '
        f"{len({case.profile_id for case in queue})}, with {len(queue)} `not_found` "
        f"must-haves between them.",
        f"- Worth sending (labelled met or unknown): **{worth}** of {len(queue)}.",
        "",
        "| Query | Worth-sending cases in the first half of the queue "
        "| Queue length needed to reach all of them |",
        "|---|---|---|",
    ]
    for name, key in (
        ("Must-have text", lambda c: c.strength_text),
        ("One-line definition", lambda c: c.strength_definition),
    ):
        ordered = sorted(queue, key=key, reverse=True)
        half = ordered[: len(ordered) // 2]
        positions = [i + 1 for i, case in enumerate(ordered) if case.worth_sending]
        reach = f"{max(positions)} of {len(ordered)}" if positions else "-"
        lines.append(f"| {name} | {sum(c.worth_sending for c in half)} of {worth} | {reach} |")
    by_definition = sorted(queue, key=lambda c: c.strength_definition, reverse=True)
    lines += [
        "",
        "Worth-sending cases and their place in the queue (definition query):",
        "",
        "| Profile | Must-have | Place | Strength |",
        "|---|---|---|---|",
        *(
            f"| {case.profile_id} | {case.requirement.id} | {place} of {len(by_definition)} "
            f"| {case.strength_definition:.3f} |"
            for place, case in enumerate(by_definition, start=1)
            if case.worth_sending
        ),
        "",
        f"## 2. One run per brief (top {RETRIEVED_PER_BRIEF} retrieved from all profiles)",
        "",
        "| Brief | Shortlist | Provisional | Excluded | Sent for a second opinion "
        "| Reranking time |",
        "|---|---|---|---|---|---|",
        *(
            f"| {run.brief_id} | {run.shortlist} | {run.provisional} | {run.excluded} "
            f"| {run.sent} | {run.rerank_seconds:.2f} s |"
            for run in runs
        ),
        "",
        "Only the shortlist and provisional lists are reranked; excluded candidates are not.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
