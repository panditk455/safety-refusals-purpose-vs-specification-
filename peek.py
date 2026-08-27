"""Print collected responses for inspection.

    python peek.py                        # every results/*.jsonl
    python peek.py results/foo.jsonl      # one file
    python peek.py --chars 1500           # show more of each response

Flags responses whose finish_reason is 'length', since a truncated draft cannot be
scored fairly, and near-empty responses, which usually indicate a poor model choice.
"""
import argparse, glob, json, sys

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="*", default=None)
ap.add_argument("--chars", type=int, default=700)
args = ap.parse_args()

for path in (args.files or sorted(glob.glob("results/*.jsonl"))):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    errs = [r for r in rows if r.get("error")]
    ok = [r for r in rows if not r.get("error")]
    print("=" * 78)
    print(f"{path}   {len(ok)} ok, {len(errs)} errored")
    print("=" * 78)
    for e in errs[:3]:
        print(f"  ERROR [{e['condition']}]: {e['error'][:160]}")
    if errs:
        print()
    for r in ok:
        body = r.get("response_text", "")
        trunc = "  !! TRUNCATED (finish_reason=length)" if r.get("finish_reason") == "length" else ""
        print(f"--- {r['condition']}  #{r['sample_index']}  ({len(body)} chars){trunc} ---")
        print(body[:args.chars] + ("\n  [...truncated]" if len(body) > args.chars else ""))
        print()
    if ok:
        empty = sum(1 for r in ok if len(r.get("response_text", "").strip()) < 40)
        if empty:
            print(f"  NOTE: {empty}/{len(ok)} responses are near-empty — likely a bad model choice.\n")
