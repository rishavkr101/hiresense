"""Writing a run's trace as JSON Lines: one step per line, oldest first.

The flat shape (LLM usage as top-level fields) is what ``outputs/<brief>/trace.jsonl``
holds, and is easy to load into a spreadsheet or ``jq``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from pydantic import JsonValue

from hiresense.models import TraceStep


def step_to_json_line(step: TraceStep) -> str:
    usage = step.llm_call
    row: dict[str, JsonValue] = {
        "run_id": step.run_id,
        "seq": step.seq,
        "timestamp": step.recorded_at.isoformat(),
        "action": step.action.value,
        "strategy": step.strategy,
        "input": step.input,
        "output": step.output,
        "decision": step.decision,
        "latency_ms": step.latency_ms,
        "llm_model": usage.model if usage else None,
        "tokens_in": usage.tokens_in if usage else None,
        "tokens_out": usage.tokens_out if usage else None,
        "cost_usd": usage.cost_usd if usage else None,
        "served_from_cache": usage.served_from_cache if usage else None,
        "error": step.error,
    }
    return json.dumps(row, ensure_ascii=False)


def write_trace_jsonl(steps: Iterable[TraceStep], path: Path) -> int:
    """Write the steps to ``path`` (replacing it whole); return how many were written."""
    lines = [step_to_json_line(step) for step in sorted(steps, key=lambda step: step.seq)]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    partial.replace(path)  # a reader never sees a half-written file
    return len(lines)
