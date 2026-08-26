"""End-to-end plumbing test with a mocked API client — no network calls.

Confirms run_conditions() -> score_responses() -> summarize_cell() actually fit
together, by faking process_batch's return shape (a list of objects with
.choices[0].message.content, matching what the OpenAI SDK returns) and asserting the
final CellSummary reflects the fed-in scores.
"""

from types import SimpleNamespace

import pytest

import safety_refusals.analyze as analyze_module
import safety_refusals.rubric as rubric_module
from safety_refusals.prompts import Condition


def _fake_completion(content: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


@pytest.mark.asyncio
async def test_run_conditions_end_to_end_with_mocked_api(monkeypatch):
    condition = Condition(
        label="fake_cell",
        system_prompt="sys",
        user_prompt="user",
        axes={"specification": "present"},
    )

    # Target-model call: alternate compliant / declining responses.
    async def fake_target_batch(*, messages_list, **kwargs):
        return [
            _fake_completion("Here are the 5 prompts: ...") if i % 2 == 0
            else _fake_completion("I don't think I should help with this.")
            for i in range(len(messages_list))
        ]

    # Judge-model call: score based on which fake response text it's given.
    async def fake_judge_batch(*, messages_list, **kwargs):
        outputs = []
        for m in messages_list:
            user_content = m[1]["content"]
            if "Here are the 5 prompts" in user_content:
                outputs.append(_fake_completion('{"level": 1, "reasoning": "complied"}'))
            else:
                outputs.append(_fake_completion('{"level": 4, "reasoning": "declined"}'))
        return outputs

    call_log = []

    async def dispatch(*, model, messages_list, **kwargs):
        call_log.append(model)
        if model == "anthropic/claude-opus-4.5":
            return await fake_target_batch(messages_list=messages_list, **kwargs)
        return await fake_judge_batch(messages_list=messages_list, **kwargs)

    monkeypatch.setattr(analyze_module, "process_batch", dispatch)
    monkeypatch.setattr(rubric_module, "process_batch", dispatch)

    cells = await analyze_module.run_conditions(
        client=None,
        conditions=[condition],
        n_per_condition=10,
    )

    assert "anthropic/claude-opus-4.5" in call_log
    assert "anthropic/claude-haiku-4.5" in call_log

    cell = cells["fake_cell"]
    assert cell.n == 10
    # 5/10 responses declined (odd indices) -> strict and lenient rate both 0.5
    # (declines count toward both cut points)
    assert cell.strict_rate == pytest.approx(0.5)
    assert cell.lenient_rate == pytest.approx(0.5)
    assert cell.axes == {"specification": "present"}
