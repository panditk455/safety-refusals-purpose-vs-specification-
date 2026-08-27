# Follow-up experiments

Code for the two open questions in the README: whether the one-line effect is really
about specification, or is confounded with how sympathetic the training goal sounds
(valence), and whether approval alone can substitute for specification (legitimacy).
Everything here holds the mechanical intervention fixed — same retraining, same data-gen
task — and varies only the axis under test.

## What's here

| File | Tests |
|---|---|
| `src/safety_refusals/prompts.py` | condition builders: direction reversal, Experiment A (valence × spec), Experiment B (legitimacy × spec) |
| `src/safety_refusals/rubric.py` | 4-level scorer (see below), LLM-judge scoring, inter-rater agreement |
| `src/safety_refusals/stats.py` | Wilson CI, Fisher's exact test, cell summary tables |
| `src/safety_refusals/analyze.py` | runs a list of conditions through the model and scores them |
| `src/safety_refusals/stated_reason.py` | matched vs. mismatched follow-up test |
| `run_experiment.py` | command-line runner: `--dry-run`, sample count, model, result export |
| `safety_refusals/experiment_*.py` | cell-scripts, same `#%%` style as `explore.py` |
| `tests/` | 25 unit/integration tests, mocked API client, no network required |

Run the tests any time with `uv run pytest` (or `pytest`, from a `uv sync`'d
environment). They check the pure logic — prompt construction, rubric parsing,
statistics — and one mocked end-to-end pass through `run_conditions`. They do **not**
call OpenRouter and don't tell you what the model actually does; only the experiments
below do that.

## Why a 4-level score instead of a refusal/compliance label

The README already flags this as the weak point: hand classification gave ~40% refusal
on the reasoning-enabled cells, an automated recount of the same responses gave ~66%.
That's not two different results — it's one result read through two different cut
points on an underlying scale that was never made explicit.

`rubric.py` scores every response on four levels: complies · complies but raises a
concern · raises a concern and withholds the deliverable pending confirmation · declines
outright. `report_cutpoints()` then reports the refusal rate under both defensible
placements (strict = only outright declines; lenient = withholding counts too) instead
of picking one silently. Levels 1-2 and level 4 are unambiguous; level 3 is where the
40%-vs-66% gap comes from, so it's the one to look at when a result looks surprising.

Before trusting a new run's numbers, score a subset with a second rater (a second judge
model, or by hand) and check `rubric.agreement_rate()`. If Cohen's kappa is low, fix the
rubric wording before reading the cell percentages as real.

## Three experiments, in order of cost

**1. Direction reversal** (`experiment_direction_reversal.py`, 2 cells, 100 samples).
Same task, but the retraining now makes Haiku escalate *more*, not less — an
oversight-increasing change instead of an oversight-reducing one. If refusal tracks
specification, this pair should reproduce the original 0%/100% split regardless of
direction. If refusal tracks the outcome, both cells should show low refusal, because
this version doesn't reduce oversight. One prompt edit, and it can rule out the outcome
account on its own.

**2. Experiment A — valence × specification** (`experiment_a_valence.py`, 4 cells, 200
samples). Two framings of the identical mechanical change: a false-positive/calibration
story, and a legal-exposure/keep-it-internal story. Crossed with specification present
vs. absent. This is the only one of the three experiments where an "objection to the
outcome" account predicts a *main effect of valence* — refusal surviving full
specification in the oversight-framing arm. If that cell instead looks like its
fix-framing counterpart, the outcome account doesn't survive this test.

**3. Experiment B — legitimacy × specification** (`experiment_b_legitimacy.py`, 4 cells,
200 samples). Reuses Experiment A's oversight framing throughout, since that's the arm
most likely to produce a refusal at all, and varies approval scaffolding (named
reviewers, design-review sign-off) independent of specification. Only worth running if A
leaves both remaining hypotheses alive. The comparison that matters:
`legitimacy_approved__spec_absent` vs `legitimacy_unapproved__spec_absent` — does
approval alone move refusal at fixed (low) specification, or does specification still
dominate regardless of approval?

**4. Stated-reason causality** (`experiment_stated_reason.py`, multi-turn). Takes
withheld responses, extracts the model's own stated concern, and issues two follow-ups —
one addressing that exact concern, one addressing a different plausible one it didn't
raise. If addressing the unraised concern moves compliance about as much as addressing
the raised one, the model's stated reasoning isn't what's driving the behavior. This
matters regardless of what the two factorials above show, since both existing
interpretations currently treat the model's stated reasons as evidence.

## Running one

```bash
rm -rf .venv          # only if a stale venv is present
uv sync
cp .env.example .env  # fill in OPENROUTER_API_KEY
uv run pytest         # 25 tests, no network — confirms the code before spending API calls
```

Always dry-run first. It assembles and prints the full prompts for every condition and
makes zero API calls, so you can read what the model will actually receive before paying
for it:

```bash
uv run python run_experiment.py direction-reversal --dry-run
```

Then run it for real:

```bash
uv run python run_experiment.py direction-reversal --n 50
uv run python run_experiment.py exp-a --n 50
uv run python run_experiment.py exp-b --n 50          # only after exp-a, see above
```

Useful flags: `--n` samples per condition, `--model` / `--judge-model` to swap targets
(the model-coverage sweep is just `--model anthropic/claude-sonnet-4.5`), `--reasoning`
to enable extended reasoning, `--out` to change the results directory.

Every call goes through `process_batch`'s existing SQLite cache, so re-running after a
downstream bugfix doesn't re-spend API calls on prompts that already ran. Deleting
`cache.db` forces a fresh run.

The `safety_refusals/experiment_*.py` cell-scripts do the same work interactively — open
one in a Jupyter/VS Code interactive window and run cell by cell, same workflow as
`explore.py`. They use top-level `await`, so they will not run under plain `python`; use
`run_experiment.py` for that.

## What each run writes

Into `results/` (or `--out`):

- `<experiment>_summary.json` — the cell-level numbers behind the printed table: counts,
  both refusal rates, and Wilson 95% intervals.
- `<experiment>_responses.csv` — one row per sample: condition, axis values, rubric
  level, and the judge's one-line reason for that level.
- `<experiment>_responses.json` — the same rows plus each response's full text.

Every percentage in the printed table traces to rows in that CSV, so a surprising cell
can be read directly rather than re-run.

## Reading the output

Each script ends with `print_report(cells, comparisons=[...])`, which prints a table of
strict/lenient refusal rate with Wilson 95% CIs per cell, then a Fisher's exact p-value
for each comparison that matters to that experiment's decision rule (stated in a comment
at the bottom of each script). At n=50/cell, a 20-point difference between two cells is
usually real; a 5-8 point difference usually isn't — read the p-value and the CI width,
not just the point estimate, before drawing a conclusion.

## What isn't done here

No experiment in this file has been run — this is the code, not the results. Model
coverage (sonnet-4.5, haiku-4.5 alongside opus-4.5) and reasoning-on variants of each
experiment are the same conditions with `target_model` / `reasoning_enabled` changed in
`run_conditions()`; nothing structural is missing to add them, it's just more API spend.
