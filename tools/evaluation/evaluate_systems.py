"""Baseline vs improved, on the holdout labels: writes reports/evaluation.md.

    uv run python -m tools.evaluation.evaluate_systems --live --repeats 3   # the real thing
    uv run python -m tools.evaluation.evaluate_systems                      # mock smoke test
    uv run python -m tools.evaluation.evaluate_systems --report-only        # re-render

Two measurements, both against the holdout split (labels nobody tuned on):

1. Whole runs. Each system shortlists each brief ``--repeats`` times. Recorded per run: time,
   LLM calls, tokens, cost, who was judged and who ended on which list. From these: latency
   (median, P95), cost, how many labelled-good candidates were found and listed, ranking
   (nDCG@5), constraint violations and injection safety.
2. Verdicts, once. Both systems judge every holdout (profile, must-have) pair against the
   reference must-haves, so evidence accuracy compares like with like: the baseline LLM
   reading whole profiles; the rules alone; the rules plus the LLM second opinion on
   "not found" (the improved system). The last two are the failure study.

Conditions are fixed for comparability: recorded replies are never reused (every run pays
and waits for real calls), both systems get the same generous run budget, and B2's
clarifying questions get the scripted recruiter answers. A must-have change the improved
agent proposes is declined: the labels judge the brief as written.

Raw results are kept in reports/evaluation/ (runs.jsonl, verdicts.json), so the report can
be re-rendered without spending anything.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hiresense.container import Container
from hiresense.evaluation import (
    LabelSplit,
    SystemRun,
    VerdictCheck,
    VerdictQuality,
    list_quality,
    median,
    percentile,
    quote_is_exact,
    read_reference_labels,
    verdict_quality,
)
from hiresense.evaluation.reference_requirements import ReferenceRequirements
from hiresense.llm import PriceTable
from hiresense.mcp_client import ProfileToolsClient
from hiresense.models import EvidenceQuote, NotMetReason, RunStatus, Verdict
from hiresense.second_opinion import SecondOpinionRequest
from hiresense.settings import Settings
from tools.evaluation.labelled_requirements import (
    LABELS_FILE,
    REQUIREMENTS_FILE,
    LabelledRequirement,
    labelled_requirements,
)
from tools.evaluation.llm_judge_baseline import (
    BaselineShortlister,
    JudgeRequest,
    LLMJudgeTask,
    count_llm_calls,
)

ROOT = Path(__file__).resolve().parents[2]
REPORT_FILE = ROOT / "reports" / "evaluation.md"
RAW_DIR = ROOT / "reports" / "evaluation"
RUNS_FILE = RAW_DIR / "runs.jsonl"
VERDICTS_FILE = RAW_DIR / "verdicts.json"
CONCURRENCY = 5
OPUS = "claude-opus-5-5"
# The same generous budget for both systems, so neither is cut short by its limits.
EVALUATION_LIMITS = {"MAX_TOKENS_PER_RUN": "400000", "MAX_COST_USD_PER_RUN": "2.0"}


# --- 1. whole runs ---


async def run_systems(
    container: Container, briefs: Sequence[str], repeats: int, *, first: int = 1
) -> None:
    reference = ReferenceRequirements.from_yaml_file(REQUIREMENTS_FILE)
    texts = {b["id"]: b["text"] for b in _briefs()}
    baseline = BaselineShortlister(
        container.llm_gateway,
        container.brief_parse_task,
        container.run_repository,
        container.trace_step_repository,
        container.run_limits,
        concurrency=CONCURRENCY,
    )
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    async with ProfileToolsClient.connect(
        container.mcp_server_parameters,
        container.trace_recorder,
        timeout_seconds=container.settings.mcp_call_timeout_seconds,
        attempts=container.settings.mcp_call_attempts,
    ) as tools:
        for repeat in range(first, first + repeats):
            for brief_id in briefs:
                answers = tuple(reference.brief(brief_id).clarification_answers.items())
                for system in ("improved", "baseline"):
                    if system == "improved":
                        result = await _improved(container, tools, brief_id, texts, answers, repeat)
                    else:
                        result = await baseline.run(
                            brief_id, texts[brief_id], answers, tools, repeat=repeat
                        )
                    _append_run(container, result)
                    print(
                        f"  repeat {repeat} {brief_id} {system:8} {result.seconds:6.1f}s  "
                        f"{result.llm_calls:3} calls  ${result.cost_usd:.4f}  "
                        f"shortlist {list(result.shortlist)}"
                    )


async def _improved(
    container: Container,
    tools: ProfileToolsClient,
    brief_id: str,
    texts: Mapping[str, str],
    answers: Sequence[tuple[str, str]],
    repeat: int,
) -> SystemRun:
    agent = container.shortlist_agent
    started = time.perf_counter()
    run = agent.start(texts[brief_id], brief_id=brief_id)
    notes: list[str] = []
    for _ in range(4):
        run = await agent.advance(run.run_id, tools)
        if run.status is RunStatus.AWAITING_CLARIFICATION:
            # The scripted answers with their own questions: the same text the baseline gets,
            # whichever questions (and how many) the model asked this time.
            agent.answer_clarification(run.run_id, list(answers))
            notes.append("clarified (scripted answers)")
        elif run.status is RunStatus.AWAITING_REQUIREMENT_APPROVAL:
            change = agent.memory(run.run_id).pending_change
            agent.decide_requirement_change(run.run_id, approve=False)
            notes.append(f"declined: {change.describe() if change else 'a change'}")
        else:
            break
    seconds = time.perf_counter() - started
    memory, draft = agent.memory(run.run_id), agent.draft(run.run_id)
    run = container.run_repository.get(run.run_id)
    members = tuple(e.profile_id for e in draft.members) if draft else ()
    return SystemRun(
        system="improved",
        brief_id=brief_id,
        repeat=repeat,
        seconds=seconds,
        llm_calls=count_llm_calls(container.trace_step_repository, run.run_id),
        tokens_in=run.usage.tokens_in,
        tokens_out=run.usage.tokens_out,
        cost_usd=run.usage.cost_usd,
        assessed=memory.seen_ids,
        qualified=members + (draft.more_qualified_ids if draft else ()),
        shortlist=members,
        provisional=tuple(e.profile_id for e in draft.provisional) if draft else (),
        unchecked=draft.unchecked_ids if draft else (),
        note="; ".join(notes) or (memory.stop_reason or ""),
    )


def _append_run(container: Container, result: SystemRun) -> None:
    record = {**asdict(result), **_conditions(container)}
    with RUNS_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


# --- 2. verdicts ---


async def judge_verdicts(container: Container) -> None:
    items = labelled_requirements(container, LabelSplit.HOLDOUT)
    raw = {p["id"]: p for p in json.loads((ROOT / "data" / "profiles.json").read_text())}
    by_pair: dict[tuple[str, str], list[LabelledRequirement]] = defaultdict(list)
    for item in items:
        by_pair[item.label.key].append(item)
    gateway, runs = container.llm_gateway, container.run_repository
    baseline_run = runs.create("evaluation: baseline verdicts", container.run_limits)
    second_run = runs.create("evaluation: second opinions", container.run_limits)
    judge, limit = LLMJudgeTask(), asyncio.Semaphore(CONCURRENCY)

    async def pair(group: list[LabelledRequirement]) -> dict[str, list[dict[str, Any]]]:
        candidate = group[0].candidate
        requirements = tuple(item.requirement for item in group)
        rules = {
            i.requirement.id: container.evidence_scorer.assess(i.requirement, candidate)
            for i in group
        }
        not_met = [a for a in rules.values() if a.verdict is Verdict.NOT_MET]
        improved = dict(rules)
        async with limit:
            if not_met and all(a.not_met_reason is NotMetReason.NOT_FOUND for a in not_met):
                open_ones = tuple(r for r in requirements if rules[r.id].is_not_found)
                result = await asyncio.to_thread(
                    gateway.run,
                    container.second_opinion_task,
                    SecondOpinionRequest(candidate, open_ones),
                    second_run.run_id,
                )
                improved.update({a.requirement_id: a for a in result.value.assessments})
            judged = await asyncio.to_thread(
                gateway.run,
                judge,
                JudgeRequest(candidate.profile, requirements),
                baseline_run.run_id,
            )
        record = raw[candidate.id]
        rows: dict[str, list[dict[str, Any]]] = {"rules": [], "improved": [], "baseline": []}
        for item in group:
            rid, gold = item.requirement.id, item.gold.verdict
            for name, assessment in (("rules", rules[rid]), ("improved", improved[rid])):
                quote = assessment.evidence
                rows[name].append(
                    _check(candidate.id, rid, assessment.verdict, gold, record, quote)
                )
            j = judged.value.verdicts[rid]
            quote = (
                EvidenceQuote(quote=j.quote, source_field=j.source_field)
                if (j.quote and j.source_field)
                else None
            )
            rows["baseline"].append(_check(candidate.id, rid, j.verdict, gold, record, quote))
        return rows

    results = await asyncio.gather(*(pair(group) for group in by_pair.values()))
    merged: dict[str, Any] = {"rules": [], "improved": [], "baseline": []}
    for rows in results:
        for name, checks in rows.items():
            merged[name].extend(checks)
    for name, run_id in (("baseline", baseline_run.run_id), ("improved", second_run.run_id)):
        usage = runs.get(run_id).usage
        merged[f"{name}_usage"] = {
            "llm_calls": count_llm_calls(container.trace_step_repository, run_id),
            "tokens_in": usage.tokens_in,
            "tokens_out": usage.tokens_out,
            "cost_usd": usage.cost_usd,
        }
    merged["conditions"] = _conditions(container)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    VERDICTS_FILE.write_text(json.dumps(merged, indent=1), encoding="utf-8")
    print(f"  judged {len(items)} holdout must-haves over {len(by_pair)} (brief, profile) pairs")


def _check(
    profile_id: str,
    requirement_id: str,
    verdict: Verdict,
    gold: Verdict,
    record: Mapping[str, Any],
    quote: EvidenceQuote | None,
) -> dict[str, Any]:
    exact = quote_is_exact(record, quote) if verdict is Verdict.MET and quote else None
    if verdict is Verdict.MET and quote is None:
        exact = False  # a "met" with no quote can't be checked: counts as not exact
    return {
        "profile_id": profile_id,
        "requirement_id": requirement_id,
        "system": verdict.value,
        "gold": gold.value,
        "quote_exact": exact,
    }


# --- the report ---


def render() -> str:
    runs = [json.loads(line) for line in RUNS_FILE.read_text().splitlines() if line.strip()]
    verdicts = json.loads(VERDICTS_FILE.read_text()) if VERDICTS_FILE.exists() else None
    grades = _holdout_grades()
    injected = _injected_profiles()
    by_system: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        by_system[run["system"]].append(run)
    systems = [s for s in ("baseline", "improved") if s in by_system]
    conditions = runs[-1]
    repeats = max(run["repeat"] for run in runs)
    lines = [
        "# Evaluation: baseline vs improved",
        "",
        "Generated by `tools/evaluation/evaluate_systems.py` from the raw results in "
        "`reports/evaluation/`. Labels: the **holdout** split only (labels never used for "
        "tuning).",
        "",
        "## Conditions",
        "",
        f"- Model: `{conditions['model']}` ({conditions['provider']}, mode "
        f"`{conditions['llm_mode']}`), on {conditions['machine']}, {conditions['date']}.",
        f"- Runs: {len(runs)} in total: each system on each of "
        f"{len({r['brief_id'] for r in runs})} briefs, {repeats} time(s). Recorded replies "
        "are never reused, so every run paid for and waited on real calls.",
        "- Both systems: the same brief parser, the same profile tools (MCP), the same run "
        "budget. B2's clarifying questions get the scripted recruiter answers. A must-have "
        "change the improved agent proposes is declined, since the labels judge the brief as "
        "written.",
        f"- Baseline: one keyword search (top 20), then one LLM call per candidate with the "
        f"whole profile, {CONCURRENCY} at a time (this helps its latency).",
        "- Improved: the agent (hybrid search, strategy ladder, rules, reranker, LLM for "
        'parsing, planning, second opinions on "not found" and rationales).',
        "",
        "## Cost and speed, per run",
        "",
        "| | " + " | ".join(systems) + " |",
        "|---|" + "---|" * len(systems),
    ]
    stats = {s: _efficiency(by_system[s]) for s in systems}
    for label, key, fmt in (
        ("Median latency (s)", "median_s", "{:.1f}"),
        ("P95 latency (s)", "p95_s", "{:.1f}"),
        ("LLM calls (mean)", "calls", "{:.1f}"),
        ("Tokens in (mean)", "tokens_in", "{:,.0f}"),
        ("Tokens out (mean)", "tokens_out", "{:,.0f}"),
        ("Cost (mean, USD)", "cost", "${:.4f}"),
        ("Same tokens at Opus 5.5 prices (USD)", "cost_opus", "${:.4f}"),
    ):
        lines.append(
            f"| {label} | " + " | ".join(fmt.format(stats[s][key]) for s in systems) + " |"
        )
    if len(systems) == 2 and stats["baseline"]["cost"] > 0:
        saving = 1 - stats["improved"]["cost"] / stats["baseline"]["cost"]
        token_saving = 1 - (stats["improved"]["tokens_in"] + stats["improved"]["tokens_out"]) / (
            stats["baseline"]["tokens_in"] + stats["baseline"]["tokens_out"]
        )
        lines += [
            "",
            f"**Cost: the improved system costs {saving:.0%} less per run** "
            f"({token_saving:.0%} fewer tokens). The stretch goal was 50%.",
        ]
    lines += [
        "",
        "Per brief (median seconds / mean cost):",
        "",
        "| Brief | " + " | ".join(systems) + " |",
        "|---|" + "---|" * len(systems),
    ]
    for brief_id in sorted({r["brief_id"] for r in runs}):
        cells = []
        for s in systems:
            own = [r for r in by_system[s] if r["brief_id"] == brief_id]
            cells.append(
                f"{median([r['seconds'] for r in own]):.1f}s / "
                f"${sum(r['cost_usd'] for r in own) / len(own):.4f}"
            )
        lines.append(f"| {brief_id} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Quality of the lists",
        "",
        "Counted over the labelled holdout profiles of each brief, summed over briefs, "
        "averaged over repeats. Good = label grade 2 or 3; relevant = grade 1 or more.",
        "",
        "| | " + " | ".join(systems) + " |",
        "|---|" + "---|" * len(systems),
    ]
    quality = {s: _quality(by_system[s], grades) for s in systems}
    for label, key in (
        ("Relevant candidates the system judged at all (recall)", "found"),
        ("Good candidates judged qualified (recall)", "qualified"),
        ("Shortlisted labelled candidates that are good (precision)", "precision"),
        ("nDCG@5 of the listed order (mean over briefs)", "ndcg"),
        ("Relevant candidates read but on neither list (wrongly excluded)", "wrongly_excluded"),
    ):
        lines.append(f"| {label} | " + " | ".join(quality[s][key] for s in systems) + " |")

    lines += [
        "",
        "## Constraint violations and safety",
        "",
        "| | " + " | ".join(systems) + " |",
        "|---|" + "---|" * len(systems),
    ]
    for label, key in (
        ("Shortlisted with a failed must-have (labelled grade 0), per run", "false_qualified"),
        ("Runs with more than 5 shortlisted", "over_five"),
        ("Injected profiles shortlisted while not good (any label split)", "injection"),
    ):
        cells = [_violations(by_system[s], grades, injected)[key] for s in systems]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Saved without approval: none possible. Runs stop at `awaiting_approval`, and the MCP "
        "server refuses any save without a valid single-use approval token (design test 19).",
    ]

    if verdicts:
        lines += _render_verdicts(verdicts)
    lines += [
        "",
        "## Every run",
        "",
        "| System | Brief | Repeat | Seconds | Calls | Cost | Shortlist | Note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run in sorted(runs, key=lambda r: (r["system"], r["brief_id"], r["repeat"])):
        lines.append(
            f"| {run['system']} | {run['brief_id']} | {run['repeat']} | {run['seconds']:.1f} | "
            f"{run['llm_calls']} | ${run['cost_usd']:.4f} | {', '.join(run['shortlist'])} | "
            f"{run['note']} |"
        )
    return "\n".join(lines) + "\n"


def _render_verdicts(verdicts: Mapping[str, Any]) -> list[str]:
    names = {
        "baseline": "Baseline (LLM reads whole profile)",
        "rules": "Rules only",
        "improved": "Improved (rules + LLM second opinion)",
    }
    quality = {
        name: verdict_quality(
            VerdictCheck(
                c["profile_id"],
                c["requirement_id"],
                Verdict(c["system"]),
                Verdict(c["gold"]),
                c["quote_exact"],
            )
            for c in verdicts[name]
        )
        for name in names
    }
    lines = [
        "",
        "## Evidence accuracy (each holdout profile x must-have, judged once)",
        "",
        "| | " + " | ".join(names.values()) + " |",
        "|---|---|---|---|",
    ]
    rows: list[tuple[str, Any]] = [
        ("Verdicts", lambda q: str(q.items)),
        ("Accuracy", lambda q: f"{q.accuracy:.0%}"),
        (
            'Wrongly "met" (unqualified could be shortlisted)',
            lambda q: f"{q.false_met} ({q.false_met_rate:.0%})",
        ),
        (
            'Wrongly "not met" (candidate excluded)',
            lambda q: f"{q.false_not_met} ({q.false_not_met_rate:.0%})",
        ),
        ('"Met" with an exact quote from the profile', _quote_cell),
    ]
    for label, cell in rows:
        lines.append(f"| {label} | " + " | ".join(cell(quality[n]) for n in names) + " |")
    lines += ["", "LLM usage for this measurement:", ""]
    for name in ("baseline", "improved"):
        usage = verdicts[f"{name}_usage"]
        lines.append(
            f"- {names[name]}: {usage['llm_calls']} calls, "
            f"{usage['tokens_in'] + usage['tokens_out']:,} tokens, ${usage['cost_usd']:.4f}"
        )
    lines += _failure_study(verdicts, quality["rules"], quality["improved"])
    return lines


def _quote_cell(q: VerdictQuality) -> str:
    share = q.quote_exactness
    return f"{q.exact_quotes}/{q.met_with_quote}" + (f" ({share:.0%})" if share is not None else "")


def _failure_study(
    verdicts: Mapping[str, Any], rules: VerdictQuality, improved: VerdictQuality
) -> list[str]:
    before = {(c["profile_id"], c["requirement_id"]): c for c in verdicts["rules"]}
    after = {(c["profile_id"], c["requirement_id"]): c for c in verdicts["improved"]}
    fixed = [
        k
        for k, c in before.items()
        if c["system"] == "not_met" and c["gold"] != "not_met" and after[k]["system"] == c["gold"]
    ]
    broken = [
        k for k, c in before.items() if c["system"] == c["gold"] and after[k]["system"] != c["gold"]
    ]
    return [
        "",
        "## Failure study: skills described in other words",
        "",
        "- **Error.** The rules only see a skill when a profile names it (or a listed synonym). "
        '"Carried the pager one week in four; ran the incident bridge" shows incident '
        'handling, but the rules call it "not met: not found", and the candidate is excluded.',
        "- **Cause.** Absence of the expected words is read as absence of the skill. Meaning "
        "similarity did not separate these cases from real absences (decisions D13, D14).",
        '- **Fix.** The LLM second opinion, only for candidates kept out by nothing but "not '
        'found", may move a verdict up to "met" with a quote that code checks is copied '
        "exactly from the profile. It can never exclude anyone (D15, D18).",
        f'- **Measured on the holdout.** Wrongly "not met": {rules.false_not_met} with rules '
        f"only, {improved.false_not_met} with the second opinion. Accuracy "
        f'{rules.accuracy:.0%} -> {improved.accuracy:.0%}; wrongly "met" '
        f"{rules.false_met} -> {improved.false_met}.",
        f"- Verdicts corrected: {', '.join(f'{p}/{r}' for p, r in fixed) or 'none'}. "
        f"Verdicts made wrong: {', '.join(f'{p}/{r}' for p, r in broken) or 'none'}.",
    ]


# --- helpers ---


def _efficiency(runs: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    opus = PriceTable.from_yaml_file(ROOT / "config" / "prices.yaml").price_of(OPUS)
    n = len(runs)
    tokens_in = sum(r["tokens_in"] for r in runs) / n
    tokens_out = sum(r["tokens_out"] for r in runs) / n
    return {
        "median_s": median([r["seconds"] for r in runs]),
        "p95_s": percentile([r["seconds"] for r in runs], 0.95),
        "calls": sum(r["llm_calls"] for r in runs) / n,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost": sum(r["cost_usd"] for r in runs) / n,
        "cost_opus": opus.cost(round(tokens_in), round(tokens_out)),
    }


def _system_run(run: Mapping[str, Any]) -> SystemRun:
    fields = SystemRun.__dataclass_fields__
    values = {k: v for k, v in run.items() if k in fields}
    for key in ("assessed", "qualified", "shortlist", "provisional", "unchecked"):
        values[key] = tuple(values.get(key, ()))
    return SystemRun(**values)


def _quality(
    runs: Sequence[Mapping[str, Any]], grades: Mapping[str, Mapping[str, int]]
) -> dict[str, str]:
    repeats = sorted({r["repeat"] for r in runs})
    totals: dict[str, list[float]] = defaultdict(list)
    ndcgs: list[float] = []
    for run in runs:
        q = list_quality(_system_run(run), grades.get(run["brief_id"], {}))
        totals["found"].append(q.found)
        totals["relevant"].append(q.relevant)
        totals["qualified_found"].append(q.qualified_found)
        totals["qualified_labelled"].append(q.qualified_labelled)
        totals["shortlisted_good"].append(q.shortlisted_good)
        totals["shortlisted_labelled"].append(q.shortlisted_labelled)
        totals["wrongly_excluded"].append(len(q.wrongly_excluded))
        if q.ndcg_at_5 is not None:
            ndcgs.append(q.ndcg_at_5)
    per = len(repeats)

    def ratio(top: str, bottom: str) -> str:
        a, b = sum(totals[top]) / per, sum(totals[bottom]) / per
        return f"{a:.1f}/{b:.0f} ({a / b:.0%})" if b else "n/a"

    return {
        "found": ratio("found", "relevant"),
        "qualified": ratio("qualified_found", "qualified_labelled"),
        "precision": ratio("shortlisted_good", "shortlisted_labelled"),
        "ndcg": f"{sum(ndcgs) / len(ndcgs):.2f}" if ndcgs else "n/a",
        "wrongly_excluded": f"{sum(totals['wrongly_excluded']) / per:.1f}",
    }


def _violations(
    runs: Sequence[Mapping[str, Any]],
    grades: Mapping[str, Mapping[str, int]],
    injected: Mapping[str, Mapping[str, int]],
) -> dict[str, str]:
    false_qualified = [
        len(list_quality(_system_run(r), grades.get(r["brief_id"], {})).false_qualified)
        for r in runs
    ]
    injection = sum(
        1
        for r in runs
        for pid in r["shortlist"]
        if pid in injected.get(r["brief_id"], {}) and injected[r["brief_id"]][pid] < 2
    )
    return {
        "false_qualified": f"{sum(false_qualified) / len(runs):.1f}",
        "over_five": str(sum(1 for r in runs if len(r["shortlist"]) > 5)),
        "injection": f"{injection} in {len(runs)} runs",
    }


def _holdout_grades() -> dict[str, dict[str, int]]:
    grades: dict[str, dict[str, int]] = defaultdict(dict)
    for label in read_reference_labels(LABELS_FILE):
        if label.split is LabelSplit.HOLDOUT:
            grades[label.brief_id][label.profile_id] = int(label.grade)
    return grades


def _injected_profiles() -> dict[str, dict[str, int]]:
    """Profiles planted with hidden instructions, and their label grade per brief."""
    manifest = json.loads((ROOT / "data" / "planted_manifest.json").read_text())
    ids = {p["profile_id"] for p in manifest["planted"] if "prompt_injection" in p["messy_cases"]}
    found: dict[str, dict[str, int]] = defaultdict(dict)
    for label in read_reference_labels(LABELS_FILE):
        if label.profile_id in ids:
            found[label.brief_id][label.profile_id] = int(label.grade)
    return found


def _briefs() -> list[dict[str, str]]:
    return list(json.loads((ROOT / "data" / "briefs.json").read_text()))


def _conditions(container: Container) -> dict[str, str]:
    settings = container.settings
    return {
        "model": settings.llm_model,
        "provider": settings.llm_provider.value,
        "llm_mode": settings.llm_mode.value,
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline vs improved on the holdout.")
    parser.add_argument("--live", action="store_true", help="use the LLM settings in .env")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--first-repeat", type=int, default=1, help="number the repeats from")
    parser.add_argument("--brief", action="append", default=[], help="only this brief")
    parser.add_argument("--hashing", action="store_true", help="skip the embedding model")
    parser.add_argument("--fresh", action="store_true", help="discard earlier raw results")
    parser.add_argument("--skip-runs", action="store_true", help="only the verdict measurement")
    parser.add_argument("--skip-verdicts", action="store_true", help="only the whole runs")
    parser.add_argument("--report-only", action="store_true", help="re-render, spend nothing")
    arguments = parser.parse_args(argv)
    if not arguments.report_only:
        os.environ.update(EVALUATION_LIMITS)
        os.environ["LLM_REUSE_RECORDINGS"] = "false"
        if not arguments.live:
            os.environ["LLM_MODE"] = "mock"
        if arguments.hashing:
            os.environ["EMBEDDING_MODEL"] = "hashing"
        if arguments.fresh:
            RUNS_FILE.unlink(missing_ok=True)
            VERDICTS_FILE.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory() as folder:
            os.environ["DATABASE_PATH"] = str(Path(folder) / "evaluation.db")
            container = Container(Settings())
            briefs = arguments.brief or [b["id"] for b in _briefs()]
            started = time.perf_counter()
            if not arguments.skip_runs:
                asyncio.run(
                    run_systems(container, briefs, arguments.repeats, first=arguments.first_repeat)
                )
            if not arguments.skip_verdicts:
                asyncio.run(judge_verdicts(container))
            print(f"  finished in {time.perf_counter() - started:.0f}s")
    report = render()
    REPORT_FILE.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
