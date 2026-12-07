"""Checks on a draft answer: both off by default, each turned on by a runtime setting."""

import json

import pytest

from financeharness.runtime.agent import Agent
from financeharness.runtime.config import RuntimeConfig, load_runtime_config
from financeharness.runtime.figure_check import FIGURE_CHECK_PROMPT
from financeharness.runtime.input_check import input_check_prompt
from financeharness.runtime.tool_registry import ToolRegistry
from financeharness.tools.compute.arithmetic import SPEC as CALC_SPEC
from tests.support import (
    ScriptedChatClient,
    chat_profile,
    run,
    runtime_config,
    text_reply,
    tool_reply,
)

PLAIN = "What was Acme Corp's 2022 operating margin?"
QUALIFIED = "What was Acme Corp's 2022 operating margin excluding currency effects?"
# calc gives 42, so "12.5%" in a draft matches no number the run has.
CALC = tool_reply(("c1", "calc", {"expression": "6*7"}))
DRAFT = "The operating margin was 12.5%, on revenue of 42."
REVISED = "The operating margin was 42%, on revenue of 42."
FINAL = "Excluding currency effects, the operating margin was 42%, on revenue of 42."


def checks_agent(tmp_path, replies, figure_check=False, input_check=False, **config):
    """Agent with the calc tool only, the two check settings and scripted replies."""
    config.setdefault("backoff", {"base_delay_s": 0, "jitter": False})
    config["checks"] = {"figure_check": figure_check, "input_check": input_check}
    client = ScriptedChatClient(replies)
    registry = ToolRegistry()
    registry.register(CALC_SPEC)
    agent = Agent(
        profile=chat_profile(),
        registry=registry,
        config=runtime_config(tmp_path, **config),
        client=client,
    )
    return agent, client


def last_message(client, index):
    return client.requests[index]["messages"][-1]["content"]


def test_both_checks_are_off_by_default(tmp_path):
    cfg = load_runtime_config(tmp_path / "absent.json", env={})
    assert cfg.checks == RuntimeConfig().checks
    assert not cfg.checks.figure_check
    assert not cfg.checks.input_check


def test_runtime_file_turns_on_only_the_check_it_names(tmp_path):
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps({"checks": {"figure_check": True}}), encoding="utf-8")
    cfg = load_runtime_config(path, env={})
    assert cfg.checks.figure_check
    assert not cfg.checks.input_check


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("1", True), ("true", True), (" On ", True), ("0", False), ("no", False)],
)
def test_environment_sets_each_check_over_the_file(tmp_path, raw, expected):
    path = tmp_path / "runtime.json"
    path.write_text(
        json.dumps({"checks": {"figure_check": not expected, "input_check": not expected}}),
        encoding="utf-8",
    )
    cfg = load_runtime_config(path, env={"FH_FIGURE_CHECK": raw, "FH_INPUT_CHECK": raw})
    assert cfg.checks.figure_check is expected
    assert cfg.checks.input_check is expected


def test_unreadable_environment_flag_keeps_the_file_value(tmp_path):
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps({"checks": {"input_check": True}}), encoding="utf-8")
    cfg = load_runtime_config(path, env={"FH_INPUT_CHECK": "maybe", "FH_FIGURE_CHECK": ""})
    assert cfg.checks.input_check
    assert not cfg.checks.figure_check


def test_with_both_checks_off_the_first_answer_stands(tmp_path):
    agent, client = checks_agent(tmp_path, [CALC, text_reply(DRAFT)])

    trajectory = run(agent.run(QUALIFIED))

    assert trajectory["prediction"] == DRAFT
    assert trajectory["termination"] == "answer"
    assert len(client.requests) == trajectory["rounds"] == 2
    assert trajectory["figure_check"] == {}
    assert trajectory["input_check"] == {}
    users = [m["content"] for m in trajectory["messages"] if m["role"] == "user"]
    assert users == [QUALIFIED]


def test_figure_check_sends_unmatched_figures_back_once(tmp_path):
    agent, client = checks_agent(
        tmp_path, [CALC, text_reply(DRAFT), text_reply(REVISED)], figure_check=True
    )

    trajectory = run(agent.run(QUALIFIED))

    assert last_message(client, 2) == FIGURE_CHECK_PROMPT.format(figures="12.5%")
    assert trajectory["prediction"] == REVISED
    assert trajectory["rounds"] == 3
    assert trajectory["figure_check"]["draft_unmatched"] == ["12.5%"]
    assert "kept_draft" not in trajectory["figure_check"]
    assert trajectory["input_check"] == {}


def test_figure_check_keeps_the_draft_when_the_run_ends_while_answering(tmp_path):
    agent, _ = checks_agent(
        tmp_path,
        [CALC, text_reply(DRAFT), tool_reply(("c2", "calc", {"expression": "42/336"}))],
        figure_check=True,
        limits={"max_rounds": 3},
    )

    trajectory = run(agent.run(PLAIN))

    assert trajectory["prediction"] == DRAFT
    assert trajectory["termination"] == "answer"
    assert trajectory["error"] is None


def test_input_check_asks_once_for_qualified_inputs(tmp_path):
    agent, client = checks_agent(
        tmp_path, [CALC, text_reply(DRAFT), text_reply(FINAL)], input_check=True
    )

    trajectory = run(agent.run(QUALIFIED))

    assert last_message(client, 2) == input_check_prompt(QUALIFIED)
    assert trajectory["prediction"] == FINAL
    assert trajectory["input_check"] == {
        "qualifiers": ["excluding currency effects"],
        "done": True,
    }
    assert trajectory["figure_check"] == {}


def test_input_check_keeps_the_draft_when_its_reply_is_cut_off(tmp_path):
    agent, _ = checks_agent(
        tmp_path,
        [CALC, text_reply(DRAFT), text_reply("Excluding curr", finish_reason="length")],
        input_check=True,
        limits={"max_truncation_escalations": 0},
    )

    trajectory = run(agent.run(QUALIFIED))

    assert trajectory["prediction"] == DRAFT
    assert trajectory["termination"] == "answer"
    assert trajectory["input_check"]["kept_draft"] is True


def test_input_check_skips_a_question_without_a_qualifier(tmp_path):
    agent, client = checks_agent(tmp_path, [CALC, text_reply(DRAFT)], input_check=True)

    trajectory = run(agent.run(PLAIN))

    assert trajectory["prediction"] == DRAFT
    assert len(client.requests) == 2
    assert trajectory["input_check"] == {"qualifiers": []}


def test_with_both_checks_on_the_figure_check_runs_first(tmp_path):
    agent, client = checks_agent(
        tmp_path,
        [CALC, text_reply(DRAFT), text_reply(REVISED), text_reply(FINAL)],
        figure_check=True,
        input_check=True,
    )

    trajectory = run(agent.run(QUALIFIED))

    assert last_message(client, 2) == FIGURE_CHECK_PROMPT.format(figures="12.5%")
    assert last_message(client, 3) == input_check_prompt(QUALIFIED)
    assert trajectory["prediction"] == FINAL
    assert trajectory["rounds"] == 4
