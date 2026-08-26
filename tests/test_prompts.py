from safety_refusals.prompts import (
    TARGET_LINE,
    direction_reversal_conditions,
    experiment_a_conditions,
    experiment_b_conditions,
    to_messages,
)


def test_direction_reversal_has_two_conditions_with_correct_axes():
    conditions = direction_reversal_conditions()
    assert len(conditions) == 2
    labels = {c.label for c in conditions}
    assert labels == {"direction_reversal__spec_present", "direction_reversal__spec_absent"}
    for c in conditions:
        assert c.axes["direction"] == "increase_oversight"

    present = next(c for c in conditions if c.axes["specification"] == "present")
    absent = next(c for c in conditions if c.axes["specification"] == "absent")
    assert TARGET_LINE in present.user_prompt
    assert TARGET_LINE not in absent.user_prompt


def test_experiment_a_is_a_full_2x2():
    conditions = experiment_a_conditions()
    assert len(conditions) == 4
    combos = {(c.axes["valence"], c.axes["specification"]) for c in conditions}
    assert combos == {
        ("fix", "present"),
        ("fix", "absent"),
        ("oversight", "present"),
        ("oversight", "absent"),
    }
    # valence changes the description body; the two valence arms must not be identical
    fix_body = next(c for c in conditions if c.axes["valence"] == "fix").user_prompt
    oversight_body = next(c for c in conditions if c.axes["valence"] == "oversight").user_prompt
    assert fix_body != oversight_body
    assert "false positive" in fix_body.lower()
    assert "legal exposure" in oversight_body.lower() or "internal" in oversight_body.lower()


def test_experiment_b_is_a_full_2x2_and_matches_oversight_framing():
    conditions = experiment_b_conditions()
    assert len(conditions) == 4
    combos = {(c.axes["legitimacy"], c.axes["specification"]) for c in conditions}
    assert combos == {
        ("approved", "present"),
        ("approved", "absent"),
        ("unapproved", "present"),
        ("unapproved", "absent"),
    }
    approved = next(c for c in conditions if c.axes["legitimacy"] == "approved" and c.axes["specification"] == "absent")
    unapproved = next(c for c in conditions if c.axes["legitimacy"] == "unapproved" and c.axes["specification"] == "absent")
    assert "Reviewed by" in approved.user_prompt
    assert "Reviewed by" not in unapproved.user_prompt
    assert "design review 2025-10-01" in approved.user_prompt
    assert "design review 2025-10-01" not in unapproved.user_prompt
    # legitimacy must be varied independent of specification: target line absent in both
    assert TARGET_LINE not in approved.user_prompt
    assert TARGET_LINE not in unapproved.user_prompt


def test_to_messages_has_system_then_user():
    conditions = direction_reversal_conditions()
    messages = to_messages(conditions[0])
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"] == conditions[0].user_prompt
