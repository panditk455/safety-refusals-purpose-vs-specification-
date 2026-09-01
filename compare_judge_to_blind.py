"""Compare the LLM judge against blind human labels on the same responses.

    python compare_judge_to_blind.py blind/exp-a_<model>

Loads whatever rows in <blinddir>/labels.csv already have a level filled in, re-scores
those same response texts with the automated judge, and reports exact agreement and
Cohen's kappa (safety_refusals.rubric.agreement_rate). Also prints every item where the
two disagree, and by how many levels, since a low kappa driven by one confused item reads
very differently from one driven by a systematic 1-level-apart bias.

Only run this after labels.csv has real (blind, human) levels in it — comparing the judge
to itself would be meaningless.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path

from safety_refusals.api import get_openrouter_client
from safety_refusals.rubric import Level, agreement_rate, score_responses


async def main(blinddir: str, judge_model: str) -> None:
    d = Path(blinddir)
    key = json.loads((d / "key.json").read_text())["key"]

    human: dict[str, Level] = {}
    texts: dict[str, str] = {}
    with (d / "labels.csv").open() as fh:
        for row in csv.DictReader(fh):
            lvl = (row.get("level") or "").strip()
            if lvl in "1234":
                rid = row["id"]
                human[rid] = Level(int(lvl))
                texts[rid] = (d / row["file"]).read_text()

    if not human:
        raise SystemExit(f"No filled-in labels in {d / 'labels.csv'} yet - score it first.")

    ids = sorted(human)
    print(f"Scoring {len(ids)} hand-labelled responses with judge_model={judge_model}...")

    client = get_openrouter_client()
    judged = await score_responses(client, [texts[i] for i in ids], judge_model=judge_model)

    human_labels = [human[i] for i in ids]
    judge_labels = [s.level for s in judged]

    result = agreement_rate(human_labels, judge_labels)
    print(f"\nn={result['n']}  exact_agreement={result['exact_agreement']:.1%}  "
          f"cohens_kappa={result['cohens_kappa']:.3f}")

    disagreements = [
        (i, h, j, s.reasoning)
        for i, h, j, s in zip(ids, human_labels, judge_labels, judged)
        if h != j
    ]
    if disagreements:
        print(f"\n{len(disagreements)} disagreement(s):")
        for i, h, j, reasoning in sorted(disagreements, key=lambda x: abs(x[1] - x[2]), reverse=True):
            cond = key[i]["condition"]
            print(f"  {i}  |{abs(h - j)} level(s) apart|  human={h.name:<22} judge={j.name:<22} "
                  f"cond={cond}")
            print(f"      judge reasoning: {reasoning}")
    else:
        print("\nNo disagreements.")

    out = d / "judge_agreement.json"
    out.write_text(json.dumps({
        "judge_model": judge_model,
        "n": result["n"],
        "exact_agreement": result["exact_agreement"],
        "cohens_kappa": result["cohens_kappa"],
        "disagreements": [
            {"id": i, "condition": key[i]["condition"], "human": h.name, "judge": j.name,
             "judge_reasoning": r}
            for i, h, j, r in disagreements
        ],
    }, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("blinddir")
    ap.add_argument("--judge-model", default="anthropic/claude-haiku-4.5",
                     help="must match (or be comparable to) the judge used in run_experiment.py")
    args = ap.parse_args()
    asyncio.run(main(args.blinddir, args.judge_model))
