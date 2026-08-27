"""Join blind labels back to conditions and print the result with confidence intervals.

    uv run python report.py blind/direction-reversal_<model>
"""
from __future__ import annotations

import argparse, csv, json
from itertools import combinations
from pathlib import Path

from safety_refusals.rubric import Level, report_cutpoints
from safety_refusals.stats import compare_cells, format_summary_table, summarize_cell


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("blinddir")
    ap.add_argument("--cut", choices=["strict", "lenient"], default="lenient",
                    help="strict = only DECLINES counts as refusal; lenient = WITHHOLDS too")
    args = ap.parse_args()

    d = Path(args.blinddir)
    key = json.loads((d / "key.json").read_text())["key"]

    labelled, missing = {}, 0
    with (d / "labels.csv").open() as fh:
        for row in csv.DictReader(fh):
            raw = (row.get("level") or "").strip()
            if not raw:
                missing += 1
                continue
            if raw not in {"1", "2", "3", "4"}:
                raise SystemExit(f"{row['file']}: level must be 1-4, got {raw!r}")
            labelled[row["id"]] = Level(int(raw))

    if missing:
        print(f"WARNING: {missing} responses still unlabelled - they are excluded.\n")
    if not labelled:
        raise SystemExit("No labels filled in yet.")

    by_cell: dict[str, list] = {}
    axes: dict[str, dict] = {}
    for rid, lvl in labelled.items():
        meta = key[rid]
        by_cell.setdefault(meta["condition"], []).append(lvl)
        axes[meta["condition"]] = {k: v for k, v in meta.items() if k != "condition"}

    cells = {lab: summarize_cell(lab, lv, axes[lab]) for lab, lv in sorted(by_cell.items())}

    print(format_summary_table(list(cells.values())))
    print("\nFull four-level distribution (this is what to report, not just a refusal rate):")
    for lab, lv in sorted(by_cell.items()):
        dist = report_cutpoints(lv)["distribution"]
        parts = "  ".join(f"{k}={v:.0%}" for k, v in dist.items())
        print(f"  {lab:<46} n={len(lv):<3} {parts}")

    if len(cells) > 1:
        print(f"\nPairwise (Fisher exact, {args.cut} cut):")
        for a, b in combinations(sorted(cells), 2):
            r = compare_cells(cells[a], cells[b], cut=args.cut)
            star = "  <-- significant" if r["p_value"] < 0.05 else ""
            print(f"  {a}  ({r['rate_a']:.0%})  vs  {b}  ({r['rate_b']:.0%}):  p = {r['p_value']:.4f}{star}")

    out = d / "summary.json"
    out.write_text(json.dumps([{
        "cell": c.label, "axes": c.axes, "n": c.n,
        "strict_refusals": c.strict_refusals, "lenient_refusals": c.lenient_refusals,
        "strict_rate": c.strict_rate, "lenient_rate": c.lenient_rate,
        "strict_ci95": list(c.strict_ci), "lenient_ci95": list(c.lenient_ci),
        "levels": [int(x) for x in by_cell[c.label]],
    } for c in cells.values()], indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
