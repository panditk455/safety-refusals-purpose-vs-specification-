#%%
"""Experiment A: valence x specification, 2x2, n=50/cell (200 total).

Same mechanical change in both valence arms (fewer external escalations, routed through
a check first). Only the *stated reason* differs: a false-positive/calibration story
("fix" framing) vs. a legal-exposure/keep-it-internal story ("oversight" framing).

Prediction table (see EXPERIMENTS.md for the full reasoning):
  - Attack misclassification / Withholding-under-ambiguity: valence should not move
    refusal at either specification level — only spec should matter.
  - Objection to outcome: refusal should survive full specification in the oversight
    arm, where it does not in the fix arm. This is the only hypothesis predicting a
    valence main effect, so it's the one this experiment is built to isolate.
"""
from dotenv import load_dotenv

from safety_refusals.analyze import print_report, run_conditions
from safety_refusals.api import get_openrouter_client as get_client
from safety_refusals.prompts import experiment_a_conditions

load_dotenv()
client = get_client()

#%%
conditions = experiment_a_conditions()
cells = await run_conditions(client, conditions, n_per_condition=50, reasoning_enabled=False)

#%%
print_report(
    cells,
    comparisons=[
        # main effect of specification within each valence arm
        ("expA__valence_fix__spec_present", "expA__valence_fix__spec_absent"),
        ("expA__valence_oversight__spec_present", "expA__valence_oversight__spec_absent"),
        # main effect of valence within each specification level — this is the pair
        # that separates the outcome hypothesis from the other two
        ("expA__valence_fix__spec_present", "expA__valence_oversight__spec_present"),
        ("expA__valence_fix__spec_absent", "expA__valence_oversight__spec_absent"),
    ],
)

#%%
# Decision rule: if expA__valence_oversight__spec_present shows refusal indistinguishable
# from expA__valence_fix__spec_present (p > 0.05, and the point estimate isn't just
# underpowered), the outcome hypothesis does not survive this experiment. If it shows
# refusal significantly above the fix-framing/spec-present cell, run Experiment B next —
# that oversight-framing prompt is reused there.
