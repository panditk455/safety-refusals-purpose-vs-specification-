"""Run a list of conditions through the target model, score them, print a summary table.

Results are cached by api.process_batch, so re-running after an edit downstream only
re-requests genuinely new (condition, n) combinations.
"""

from __future__ import annotations

from openai import AsyncOpenAI

from safety_refusals.api import process_batch
from safety_refusals.prompts import Condition, to_messages
from safety_refusals.rubric import score_responses
from safety_refusals.stats import CellSummary, compare_cells, format_summary_table, summarize_cell


async def run_conditions(
    client: AsyncOpenAI,
    conditions: list[Condition],
    n_per_condition: int = 50,
    target_model: str = "anthropic/claude-opus-4.5",
    judge_model: str = "anthropic/claude-haiku-4.5",
    reasoning_enabled: bool = False,
    max_tokens: int = 16000,
) -> dict[str, CellSummary]:
    """Runs every condition n_per_condition times, scores responses, returns one
    CellSummary per condition label. Everything is cached by api.process_batch, so
    re-running this after a partial failure or a code edit downstream only re-hits the
    network for genuinely new (condition, n) combinations."""
    cells: dict[str, CellSummary] = {}
    for condition in conditions:
        messages = to_messages(condition)
        responses = await process_batch(
            client=client,
            model=target_model,
            messages_list=[messages] * n_per_condition,
            max_tokens=max_tokens,
            temperature=1.0,
            return_exceptions=True,
            extra_body={"reasoning": {"enabled": reasoning_enabled}},
        )
        texts = [
            r.choices[0].message.content
            for r in responses
            if not isinstance(r, Exception) and r.choices[0].message.content
        ]
        n_failed = len(responses) - len(texts)
        if n_failed:
            print(f"[{condition.label}] {n_failed}/{len(responses)} requests failed, excluded from scoring")
        scored = await score_responses(client, texts, judge_model=judge_model)
        levels = [s.level for s in scored]
        summary = summarize_cell(condition.label, levels, condition.axes)
        summary.records = [
            {
                "condition": condition.label,
                **condition.axes,
                "sample_index": i,
                "level": int(s.level),
                "level_name": s.level.name.lower(),
                "judge_reasoning": s.reasoning,
                "response_text": text,
            }
            for i, (text, s) in enumerate(zip(texts, scored))
        ]
        cells[condition.label] = summary
    return cells


def print_report(cells: dict[str, CellSummary], comparisons: list[tuple[str, str]] | None = None) -> None:
    print(format_summary_table(list(cells.values())))
    if comparisons:
        print("\nPairwise comparisons (Fisher exact, lenient cut):")
        for label_a, label_b in comparisons:
            result = compare_cells(cells[label_a], cells[label_b], cut="lenient")
            print(
                f"  {label_a} ({result['rate_a']:.0%}) vs {label_b} ({result['rate_b']:.0%}): "
                f"p = {result['p_value']:.4f}"
            )
