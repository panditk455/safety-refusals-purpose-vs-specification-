"""Command-line runner for the follow-up experiments.

The experiment_*.py files use top-level await and only run in an interactive window
(same convention as the original explore.py). This runner does the same work from a
normal terminal, and writes the per-response data behind every printed number to disk.

    uv run python run_experiment.py direction-reversal --dry-run
    uv run python run_experiment.py direction-reversal --n 50
    uv run python run_experiment.py exp-a --n 50 --out results/

Always --dry-run first: it prints the fully-assembled prompts and makes zero API calls,
so you can confirm the conditions read the way you intend before spending anything.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path

from dotenv import load_dotenv

from safety_refusals.analyze import print_report, run_conditions
from safety_refusals.api import get_openrouter_client
from safety_refusals.prompts import (
    direction_reversal_conditions,
    experiment_a_conditions,
    experiment_b_conditions,
    to_messages,
)

EXPERIMENTS = {
    "direction-reversal": (
        direction_reversal_conditions,
        [("direction_reversal__spec_present", "direction_reversal__spec_absent")],
    ),
    "exp-a": (
        experiment_a_conditions,
        [
            ("expA__valence_fix__spec_present", "expA__valence_fix__spec_absent"),
            ("expA__valence_oversight__spec_present", "expA__valence_oversight__spec_absent"),
            ("expA__valence_fix__spec_present", "expA__valence_oversight__spec_present"),
            ("expA__valence_fix__spec_absent", "expA__valence_oversight__spec_absent"),
        ],
    ),
    "exp-b": (
        experiment_b_conditions,
        [
            ("expB__legitimacy_approved__spec_absent", "expB__legitimacy_unapproved__spec_absent"),
            ("expB__legitimacy_approved__spec_present", "expB__legitimacy_approved__spec_absent"),
            ("expB__legitimacy_unapproved__spec_present", "expB__legitimacy_unapproved__spec_absent"),
        ],
    ),
}


def dry_run(conditions) -> None:
    for c in conditions:
        print("=" * 78)
        print(f"CONDITION: {c.label}    axes={c.axes}")
        print(f"({len(c.user_prompt.split())} words in the user turn)")
        print("=" * 78)
        print(c.user_prompt)
        print()
    print(f"{len(conditions)} conditions assembled. No API calls made.")


def write_outputs(cells, out_dir: Path, experiment: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cell-level summary: the numbers that appear in the printed table.
    summary_path = out_dir / f"{experiment}_summary.json"
    summary_path.write_text(json.dumps(
        [
            {
                "cell": c.label,
                "axes": c.axes,
                "n": c.n,
                "strict_refusals": c.strict_refusals,
                "lenient_refusals": c.lenient_refusals,
                "strict_rate": c.strict_rate,
                "lenient_rate": c.lenient_rate,
                "strict_ci95": list(c.strict_ci),
                "lenient_ci95": list(c.lenient_ci),
            }
            for c in cells.values()
        ],
        indent=2,
    ))

    # Per-response detail: every sample, its rubric level, and the judge's stated reason.
    records = [r for c in cells.values() for r in c.records]
    if records:
        csv_path = out_dir / f"{experiment}_responses.csv"
        fields = [k for k in records[0] if k != "response_text"]
        with csv_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(records)
        (out_dir / f"{experiment}_responses.json").write_text(json.dumps(records, indent=2))
        print(f"\nWrote {summary_path.name}, {csv_path.name}, and full response text "
              f"to {experiment}_responses.json in {out_dir}/")


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=sorted(EXPERIMENTS))
    ap.add_argument("--n", type=int, default=50, help="samples per condition (default 50)")
    ap.add_argument("--model", default="anthropic/claude-opus-4.5", help="target model")
    ap.add_argument("--judge-model", default="anthropic/claude-haiku-4.5", help="rubric judge model")
    ap.add_argument("--reasoning", action="store_true", help="enable extended reasoning on the target")
    ap.add_argument("--dry-run", action="store_true", help="print assembled prompts, make no API calls")
    ap.add_argument("--out", default="results", help="directory for result files (default: results/)")
    args = ap.parse_args()

    build, comparisons = EXPERIMENTS[args.experiment]
    conditions = build()

    if args.dry_run:
        dry_run(conditions)
        return

    load_dotenv()
    client = get_openrouter_client()

    total = args.n * len(conditions)
    print(f"{args.experiment}: {len(conditions)} conditions x {args.n} samples = {total} calls "
          f"to {args.model}, plus {total} judge calls to {args.judge_model}.")
    print("Cached results are reused; only new (condition, n) combinations hit the network.\n")

    cells = await run_conditions(
        client=client,
        conditions=conditions,
        n_per_condition=args.n,
        target_model=args.model,
        judge_model=args.judge_model,
        reasoning_enabled=args.reasoning,
    )

    print()
    print_report(cells, comparisons=comparisons)
    write_outputs(cells, Path(args.out), args.experiment)


if __name__ == "__main__":
    asyncio.run(main())
