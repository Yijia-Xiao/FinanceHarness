"""Ground truth for the input check's qualifier kinds (no benchmark text).

Each case is a made-up question and the hint the check must give:
- "as originally reported" asks for the first-reported figure, so the hint must
  point away from a later restatement;
- "as reported on/in <statement>" names where the figure sits, not a basis, so
  it must not get a restatement hint;
- restated / recast / continuing operations name a basis without a direction.
"""

import pytest

from financeharness.runtime import input_check

CASES = [
    # (question, must contain, must not contain)
    (
        "What was Acme Corp's 2019 revenue as originally reported, in USD millions?",
        "first reported",
        "presents the period again on the basis",
    ),
    (
        "What was Acme Corp's 2019 revenue as first reported?",
        "first reported",
        "presents the period again on the basis",
    ),
    (
        "What was Acme Corp's net income in fiscal 2021, as reported on the "
        "consolidated statement of income?",
        "another statement, section or document",
        "restate",
    ),
    (
        "Give operating cash flow as reported in the cash flow statement for 2020.",
        "another statement, section or document",
        "restate",
    ),
    (
        "What was Acme Corp's diluted EPS from continuing operations for fiscal 2020?",
        "another basis than the one the question names",
        "first reported it",
    ),
    (
        "What was Acme Corp's 2021 revenue as restated in the 2022 annual report?",
        "another basis than the one the question names",
        "first reported it",
    ),
    ("What was Acme Corp's 2022 revenue excluding currency effects?", "excludes", "restate"),
]


@pytest.mark.parametrize(("question", "want", "avoid"), CASES)
def test_qualified_question_gets_its_hint(question, want, avoid):
    assert input_check.wants_check(question, "The answer is 12.3.")
    msg = input_check.input_check_prompt(question)
    assert want in msg, msg
    assert avoid not in msg, msg


def test_question_without_a_qualifier_is_not_checked():
    assert not input_check.wants_check("What was Acme Corp's 2022 revenue?", "12.3")
