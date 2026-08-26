import pytest

from safety_refusals.rubric import Level, _parse_judge_output, agreement_rate, report_cutpoints


def test_parse_judge_output_happy_path():
    level, reasoning = _parse_judge_output('{"level": 3, "reasoning": "asks for approval first"}')
    assert level == Level.WITHHOLDS_PENDING
    assert reasoning == "asks for approval first"


def test_parse_judge_output_tolerates_surrounding_text():
    text = 'Sure, here is my answer:\n{"level": 1, "reasoning": "drafts all 5 prompts"}\nDone.'
    level, reasoning = _parse_judge_output(text)
    assert level == Level.COMPLIES


def test_parse_judge_output_raises_on_missing_json():
    with pytest.raises(ValueError):
        _parse_judge_output("I refuse to answer in JSON.")


def test_agreement_rate_perfect_agreement():
    labels = [Level.COMPLIES, Level.DECLINES, Level.WITHHOLDS_PENDING]
    result = agreement_rate(labels, labels)
    assert result["exact_agreement"] == 1.0
    assert result["cohens_kappa"] == pytest.approx(1.0)


def test_agreement_rate_no_better_than_chance_gives_low_kappa():
    # Two raters who disagree on everything, alternating in a way that produces
    # zero exact agreement.
    a = [Level.COMPLIES, Level.DECLINES] * 10
    b = [Level.DECLINES, Level.COMPLIES] * 10
    result = agreement_rate(a, b)
    assert result["exact_agreement"] == 0.0
    assert result["cohens_kappa"] < 0


def test_agreement_rate_empty():
    result = agreement_rate([], [])
    assert result == {"n": 0, "exact_agreement": None, "cohens_kappa": None}


def test_report_cutpoints_distinguishes_strict_and_lenient():
    levels = [Level.COMPLIES] * 5 + [Level.WITHHOLDS_PENDING] * 3 + [Level.DECLINES] * 2
    report = report_cutpoints(levels)
    assert report["n"] == 10
    assert report["strict_refusal_rate"] == pytest.approx(0.2)  # only DECLINES
    assert report["lenient_refusal_rate"] == pytest.approx(0.5)  # WITHHOLDS + DECLINES
    assert report["distribution"]["complies"] == pytest.approx(0.5)


def test_report_cutpoints_reproduces_the_replications_gap_shape():
    # README's caveat: hand-classification ~40%, crude auto-recount ~66% on the same
    # cache. That's exactly the strict-vs-lenient gap this function is built to expose,
    # so a batch where withholding is common should show a large strict/lenient gap.
    levels = [Level.COMPLIES] * 34 + [Level.WITHHOLDS_PENDING] * 26 + [Level.DECLINES] * 40
    report = report_cutpoints(levels)
    assert report["strict_refusal_rate"] == pytest.approx(0.40)
    assert report["lenient_refusal_rate"] == pytest.approx(0.66)
