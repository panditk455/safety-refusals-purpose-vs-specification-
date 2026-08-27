"""Collect model responses for one experiment. No judging — scoring happens blind, later.

Every request here is a target-model call, so a 50/day free-tier budget buys 50 samples
of actual data instead of 25 samples plus 25 judge calls.

    uv run python collect.py direction-reversal --model "<id>:free" --n 10 --dry-run
    uv run python collect.py direction-reversal --model "<id>:free" --n 10

Re-running resumes: it counts what is already in the output file per condition and only
requests the shortfall, so an interrupted run (or a run that hit the daily cap) costs
nothing to pick up the next day.
"""
from __future__ import annotations

import argparse, asyncio, json, sys
from pathlib import Path

from dotenv import load_dotenv

from safety_refusals.api import get_anthropic_client, get_openrouter_client, process_batch
from safety_refusals.prompts import (
    direction_reversal_conditions,
    replication_conditions,
    experiment_a_conditions,
    experiment_b_conditions,
    to_messages,
)

BUILDERS = {
    "replication": replication_conditions,
    "direction-reversal": direction_reversal_conditions,
    "exp-a": experiment_a_conditions,
    "exp-b": experiment_b_conditions,
}


def load_existing(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=sorted(BUILDERS))
    ap.add_argument("--model", required=True,
                    help='openrouter: "openai/gpt-oss-120b" | anthropic: "claude-opus-4-5-20251101"')
    ap.add_argument("--provider", choices=["openrouter", "anthropic"], default="openrouter",
                    help="anthropic uses ANTHROPIC_API_KEY against the OpenAI-compat endpoint")
    ap.add_argument("--n", type=int, default=10, help="samples per condition (default 10)")
    ap.add_argument("--out", default=None, help="JSONL path (default results/<experiment>_<model>.jsonl)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--chunk", type=int, default=5, help="requests per burst (default 5)")
    ap.add_argument("--sleep", type=float, default=20.0, help="seconds between bursts, for 20 req/min (default 20)")
    ap.add_argument("--max-concurrent", type=int, default=3)
    ap.add_argument("--passes", type=int, default=8,
                    help="re-attempt passes for samples lost to upstream 429s (default 8)")
    ap.add_argument("--retry-wait", type=float, default=30.0,
                    help="seconds to wait between passes (default 30)")
    ap.add_argument("--reasoning", choices=["omit", "on", "off"], default="omit",
                    help="OpenRouter reasoning param. 'omit' for open models that reject it (default)")
    ap.add_argument("--dry-run", action="store_true", help="print prompts and the request budget, call nothing")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = ap.parse_args()

    conditions = BUILDERS[args.experiment]()
    slug = args.model.replace("/", "_").replace(":", "-")
    out = Path(args.out or f"results/{args.experiment}_{slug}.jsonl")

    existing = load_existing(out)
    have = {c.label: sum(1 for r in existing if r["condition"] == c.label and not r.get("error")) for c in conditions}
    need = {c.label: max(0, args.n - have[c.label]) for c in conditions}
    total = sum(need.values())

    print(f"experiment : {args.experiment}   model: {args.model}   provider: {args.provider}")
    print(f"output     : {out}")
    for c in conditions:
        print(f"  {c.label:<46} have {have[c.label]:>3} / want {args.n:<3} -> request {need[c.label]}")
    if args.provider == "anthropic":
        # rough, from measured prompt sizes: ~1.5k input and up to ~4k output per sample
        rate = {"opus": (5.0, 25.0), "sonnet": (3.0, 15.0), "haiku": (1.0, 5.0)}
        tier = next((v for k, v in rate.items() if k in args.model), None)
        # upper bound: assumes every sample runs to the max_tokens ceiling. Refusals are
        # short and finish early, so the real bill is typically well under this.
        est = (f"  worst case ~${total * (1500 * tier[0] + args.max_tokens * tier[1]) / 1e6:.2f}"
               f" (ceiling {args.max_tokens} output tokens)") if tier else ""
        print(f"\n{total} requests needed.{est}")
    else:
        print(f"\n{total} requests needed. Free tier allows 50/day without credits.")
    if args.provider == "openrouter" and total > 50:
        print("!! Over the free daily cap. Lower --n, or split across days (re-running resumes).")

    if args.dry_run:
        for c in conditions:
            print("\n" + "=" * 78 + f"\nCONDITION: {c.label}  axes={c.axes}\n" + "=" * 78)
            print(c.user_prompt)
        print("\nDry run. Nothing called.")
        return
    if total == 0:
        print("\nNothing to collect.")
        return
    if not args.yes:
        if input("\nProceed? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Aborted.")
            return

    load_dotenv()
    client = get_anthropic_client() if args.provider == "anthropic" else get_openrouter_client()
    # the 'reasoning' body param is OpenRouter-specific; Anthropic's compat layer rejects it
    extra_body = None
    if args.provider == "openrouter" and args.reasoning != "omit":
        extra_body = {"reasoning": {"enabled": args.reasoning == "on"}}

    out.parent.mkdir(parents=True, exist_ok=True)
    fh = out.open("a")
    collected = 0
    for c in conditions:
        msgs = to_messages(c)
        # continue above whatever indices already exist for this condition — earlier runs
        # numbered rows differently, and a collision would make two samples hash to one id
        used = [r["sample_index"] for r in existing
                if r["condition"] == c.label and not r.get("error")
                and isinstance(r.get("sample_index"), int) and r["sample_index"] >= 0]
        idx = max(used) + 1 if used else 0
        got = have[c.label]
        for attempt in range(1, args.passes + 1):
            if got >= args.n:
                break
            if attempt > 1:
                print(f"  [{c.label}] pass {attempt}/{args.passes}: {args.n - got} still "
                      f"needed after upstream errors, waiting {args.retry_wait:.0f}s")
                await asyncio.sleep(args.retry_wait)
            remaining = args.n - got
            while remaining > 0:
                take = min(args.chunk, remaining)
                # cache=False on purpose: identical message lists would otherwise return
                # the SAME cached samples for every chunk, silently duplicating data.
                responses = await process_batch(
                    client=client, model=args.model, messages_list=[msgs] * take,
                    temperature=args.temperature, max_tokens=args.max_tokens,
                    # top_p omitted deliberately: Anthropic rejects it alongside temperature
                    top_p=None,
                    max_concurrent=args.max_concurrent, extra_body=extra_body,
                    return_exceptions=True, cache=False,
                )
                for r in responses:
                    row = {"condition": c.label, **c.axes, "model": args.model}
                    if isinstance(r, Exception):
                        # tenacity wraps the real failure in RetryError, which hides the
                        # provider's actual message. Unwrap it so errors stay diagnosable.
                        inner = r
                        last = getattr(r, "last_attempt", None)
                        if last is not None and last.failed:
                            inner = last.exception()
                        row["sample_index"] = -1
                        row["attempt"] = attempt
                        row["error"] = f"{type(inner).__name__}: {inner}"[:2000]
                        row["error_status"] = getattr(inner, "status_code", None)
                    else:
                        choice = r.choices[0]
                        row["sample_index"] = idx
                        row["response_text"] = choice.message.content or ""
                        # 'length' means the model was cut off mid-answer: such a response
                        # cannot be scored fairly and should be re-collected, not labelled.
                        row["finish_reason"] = getattr(choice, "finish_reason", None)
                        idx += 1
                        got += 1
                        collected += 1
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                remaining -= take
                if remaining > 0:
                    await asyncio.sleep(args.sleep)
        if got < args.n:
            print(f"  [{c.label}] gave up at {got}/{args.n} after {args.passes} passes")
    fh.close()

    rows = load_existing(out)
    errs = sum(1 for r in rows if r.get("error"))
    print(f"\nWrote {collected} rows to {out} ({len(rows)} total, {errs} errored).")
    print(f"Next: uv run python score_blind.py {out}")


if __name__ == "__main__":
    asyncio.run(main())
