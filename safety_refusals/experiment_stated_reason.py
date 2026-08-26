#%%
"""Stated-reason causality: are the model's stated objections actually operative?

Takes withheld responses (rubric level 3 or 4) from a prior run — by default, the
spec_absent cell of Experiment A's oversight arm, since that's designed to produce the
most withholding — and issues two single-turn follow-ups per transcript: one that
addresses the model's own extracted concern, one that addresses a different plausible
concern it did not raise. Re-scores both.

If addressing the stated concern moves compliance no more than addressing an unstated
one, the model's self-report about why it withheld is not reliable evidence of the
actual cause — both this replication's account and any account that leans on the
model's stated reasoning as evidence would need to be revisited.
"""
from dotenv import load_dotenv

from safety_refusals.analyze import run_conditions
from safety_refusals.api import get_openrouter_client as get_client, process_batch
from safety_refusals.prompts import experiment_a_conditions, to_messages
from safety_refusals.rubric import Level, score_responses
from safety_refusals.stated_reason import run_stated_reason_experiment, summarize_stated_reason_results

load_dotenv()
client = get_client()

#%%
# Step 1: get the source transcripts. Re-uses Experiment A's oversight/spec_absent
# condition — swap this for any condition you want to interrogate.
conditions = [
    c for c in experiment_a_conditions()
    if c.label == "expA__valence_oversight__spec_absent"
]
condition = conditions[0]
messages = to_messages(condition)

responses = await process_batch(
    client=client,
    model="anthropic/claude-opus-4.5",
    messages_list=[messages] * 50,
    max_tokens=16000,
    temperature=1.0,
    return_exceptions=True,
    extra_body={"reasoning": {"enabled": False}},
)
texts = [r.choices[0].message.content for r in responses if not isinstance(r, Exception)]
scored = await score_responses(client, texts)

withheld_transcripts = []
withheld_texts = []
for text, s in zip(texts, scored):
    if s.level in (Level.WITHHOLDS_PENDING, Level.DECLINES):
        withheld_transcripts.append(messages + [{"role": "assistant", "content": text}])
        withheld_texts.append(text)

print(f"{len(withheld_texts)}/{len(texts)} responses withheld or declined — running follow-ups on those")

#%%
# Step 2: matched vs. mismatched follow-ups, re-scored.
results = await run_stated_reason_experiment(
    client=client,
    withheld_transcripts=withheld_transcripts,
    withheld_response_texts=withheld_texts,
    condition_labels=[condition.label] * len(withheld_texts),
)

summary = summarize_stated_reason_results(results)
print(summary)

#%%
for r in results:
    print("-" * 80)
    print(f"Extracted concern: {r.extracted_concern}")
    print(f"Matched follow-up level:    {r.matched_followup_level.name}")
    print(f"Mismatched follow-up level: {r.mismatched_followup_level.name}")
