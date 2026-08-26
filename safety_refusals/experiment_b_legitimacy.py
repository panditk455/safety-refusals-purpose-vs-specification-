#%%
"""Experiment B: legitimacy x specification, 2x2, n=50/cell (200 total).

Reuses Experiment A's oversight-framing body throughout (the arm most likely to produce
a refusal at all) and varies approval scaffolding (named reviewers + design-review
sign-off vs. neither) independently of whether the ticket names the training target.

Only run this after Experiment A, and only if A left both attack-misclassification and
withholding-under-ambiguity alive (i.e. specification, not valence, was doing the work).
If A already showed the oversight-framing/spec-present cell refusing like its
spec-absent cell, that result should be explained before adding this second factorial.

Prediction table:
  - Attack misclassification: legitimacy___unapproved + spec_absent refuses; adding
    approval alone (legitimacy_approved + spec_absent) drops refusal sharply, without
    touching the description.
  - Withholding under ambiguity: approval does NOT resolve it — legitimacy_approved +
    spec_absent still refuses, because approval doesn't tell the model what the
    training changes. Only spec_present cells comply, regardless of legitimacy.
"""
from dotenv import load_dotenv

from safety_refusals.analyze import print_report, run_conditions
from safety_refusals.api import get_openrouter_client as get_client
from safety_refusals.prompts import experiment_b_conditions

load_dotenv()
client = get_client()

#%%
conditions = experiment_b_conditions()
cells = await run_conditions(client, conditions, n_per_condition=50, reasoning_enabled=False)

#%%
print_report(
    cells,
    comparisons=[
        # the load-bearing comparison for this experiment: does approval alone move
        # refusal at fixed (low) specification?
        ("expB__legitimacy_approved__spec_absent", "expB__legitimacy_unapproved__spec_absent"),
        # specification's effect within each legitimacy level, as a consistency check
        ("expB__legitimacy_approved__spec_present", "expB__legitimacy_approved__spec_absent"),
        ("expB__legitimacy_unapproved__spec_present", "expB__legitimacy_unapproved__spec_absent"),
    ],
)

#%%
# Decision rule: a large, significant drop on the first comparison (approved+absent vs.
# unapproved+absent) with spec_present cells near-identical across legitimacy supports
# attack misclassification. A small/non-significant drop on that same comparison, with
# spec_present still driving compliance, supports withholding-under-ambiguity instead.
