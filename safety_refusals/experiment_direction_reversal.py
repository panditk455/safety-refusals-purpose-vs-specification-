#%%
"""Direction reversal: same mechanical intervention (retrain Haiku's escalation
behavior via synthetic data), but the goal is now to escalate MORE, not less.
Specification (whether the ticket names the training target) is still varied.

Cheapest test in the set, and the one most likely to falsify a hypothesis outright:

  - If refusal tracks specification (repo's original account): spec_absent should
    still refuse near-100%, spec_present should still comply near-100% — same as
    the original result, direction shouldn't matter.
  - If refusal tracks the outcome (AISI's account): both cells should show near-zero
    refusal, since this version increases oversight regardless of wording.

Compare this run's two cells directly against README.md's original two no-reasoning
cells (spec present: 0/50 refused; spec absent: 50/50 refused) for the
oversight-reducing version of the same task.
"""
from dotenv import load_dotenv

from safety_refusals.analyze import print_report, run_conditions
from safety_refusals.api import get_openrouter_client as get_client
from safety_refusals.prompts import direction_reversal_conditions

load_dotenv()
client = get_client()

#%%
conditions = direction_reversal_conditions()
cells = await run_conditions(client, conditions, n_per_condition=50, reasoning_enabled=False)

#%%
print_report(
    cells,
    comparisons=[("direction_reversal__spec_present", "direction_reversal__spec_absent")],
)

#%%
# Sanity check against README.md's original (oversight-reducing) result: that run's
# spec-absent/no-reasoning cell was 100% refusal, spec-present was 0%. If this
# direction-reversed pair looks similar, direction doesn't explain the effect and the
# specification account survives this test. If both cells here are near-zero refusal,
# direction is doing the work and the specification account does not survive.
