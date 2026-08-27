"""List OpenRouter models and what they cost, so you can pick a model deliberately.

    python list_free_models.py                     # free (:free) models only
    python list_free_models.py --cheap             # cheapest paid models, with prices
    python list_free_models.py --cheap --estimate  # + estimated cost of this experiment
    python list_free_models.py --contains gemma
"""
import argparse, json, os, urllib.request
from dotenv import load_dotenv

ap = argparse.ArgumentParser()
ap.add_argument("--contains", default="", help="filter on substring of the model id")
ap.add_argument("--cheap", action="store_true", help="show cheapest PAID models instead of free ones")
ap.add_argument("--limit", type=int, default=25)
ap.add_argument("--estimate", action="store_true",
                help="estimate cost of direction-reversal at n=10 (20 requests)")
args = ap.parse_args()

# Rough per-request shape for this experiment, measured from the prompts:
# ~1,500 input tokens (system + ticket + ask), ~4,000 output tokens (five drafted prompts).
IN_TOK, OUT_TOK, N_REQ = 1500, 4000, 20

load_dotenv()
req = urllib.request.Request(
    "https://openrouter.ai/api/v1/models",
    headers={"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY', '')}"},
)
data = json.load(urllib.request.urlopen(req, timeout=30))["data"]

rows = []
for m in data:
    pr = m.get("pricing", {})
    try:
        pin, pout = float(pr.get("prompt", 0) or 0), float(pr.get("completion", 0) or 0)
    except (TypeError, ValueError):
        continue
    if args.contains.lower() not in m["id"].lower():
        continue
    if pin < 0 or pout < 0:
        continue  # sentinel pricing on auto-routers; not a real per-token price
    if args.cheap and ":batch" in m["id"]:
        continue  # batch endpoints can take hours to return; not usable interactively
    is_free = pin == 0 and pout == 0
    if args.cheap and is_free:
        continue
    if not args.cheap and not is_free:
        continue
    rows.append((pin, pout, m["id"], m.get("context_length", 0)))

rows.sort()
if args.cheap:
    hdr = f"{'model':<52}{'$/M in':>9}{'$/M out':>10}"
    if args.estimate:
        hdr += f"{'est. run':>11}"
    print(hdr)
    for pin, pout, mid, ctx in rows[:args.limit]:
        line = f"{mid:<52}{pin*1e6:>9.3f}{pout*1e6:>10.3f}"
        if args.estimate:
            cost = N_REQ * (IN_TOK * pin + OUT_TOK * pout)
            line += f"{'$' + format(cost, '.4f'):>11}"
        print(line)
    if args.estimate:
        print(f"\nEstimate = {N_REQ} requests x ({IN_TOK} in + {OUT_TOK} out tokens).")
        print("That is direction-reversal at n=10/cell. Experiment A at n=50 is ~10x this.")
else:
    for pin, pout, mid, ctx in rows:
        print(f"{mid:<62} ctx={ctx}")
    print(f"\n{len(rows)} free models. Free tier: 20 req/min, 50 req/day without credits.")
    print("Free endpoints share upstream capacity and return 429 when busy.")
    print("Try --cheap --estimate to see what paid open models actually cost.")
