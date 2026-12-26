import asyncio
import json
from datetime import date, datetime
from types import SimpleNamespace

import pytest

from smart_attendance.agent.assistant import answer, ask_claude, ask_offline, parse_range
from smart_attendance.agent.mcp_server import build_server
from smart_attendance.agent.tools import (
    INSIGHT_TOOLS,
    TOOL_DEFINITIONS,
    AttendanceTools,
    exposed_tools,
)
from smart_attendance.config import Settings

from .conftest import enroll

TODAY = date(2026, 3, 4)  # a Wednesday


@pytest.fixture
def tools(db, settings):
    asha, bilal = enroll(db, "asha"), enroll(db, "bilal")
    with db.connect() as conn:
        conn.execute("UPDATE people SET created_at = '2026-01-01T00:00:00'")
    for day, person, clock in ((2, asha, (8, 30)), (2, bilal, (9, 40)), (3, asha, (8, 45)),
                               (4, asha, (8, 20))):
        db.mark_attendance(person, when=datetime(2026, 3, day, *clock))
    return AttendanceTools(settings, today=TODAY)


def test_tools_report_absences_rates_and_lateness(tools):
    on = tools.attendance_on("2026-03-03")
    assert on["absent"] == ["Bilal"] and on["present"] == [{"name": "Asha", "time": "08:45"}]
    assert tools.attendance_on("2026-03-07")["school_day"] is False
    summary = tools.attendance_summary()
    assert summary["school_days"] == 3
    assert summary["people"][0] == {"name": "Bilal", "days_present": 1, "school_days": 3,
                                    "rate": 0.333}
    assert tools.person_history("bilal")["absent_dates"] == ["2026-03-03", "2026-03-04"]
    assert [a["name"] for a in tools.late_arrivals("09:00")["arrivals"]] == ["Bilal"]


@pytest.mark.parametrize(
    "name, arguments",
    [("drop_table", {}), ("attendance_on", {"day": "tomorrow"}), ("list_people", {"x": "1"}),
     ("person_history", {}), ("person_history", {"name": "Nobody"}),
     ("late_arrivals", {"after": "9"}), ("attendance_on", {"day": 5}),
     ("attendance_summary", {"start": "2026-03-04", "end": "2026-03-01"})],
)
def test_tool_input_is_validated(tools, name, arguments):
    with pytest.raises(ValueError):
        tools.call(name, arguments)


@pytest.mark.parametrize(
    "question, expected",
    [("who is here today", (TODAY, TODAY)),
     ("absent yesterday?", (date(2026, 3, 3), date(2026, 3, 3))),
     ("last week report", (date(2026, 2, 23), date(2026, 3, 1))),
     ("this month", (date(2026, 3, 1), TODAY)),
     ("last 7 days", (date(2026, 2, 26), TODAY)),
     ("who came on monday", (date(2026, 3, 2), date(2026, 3, 2))),
     ("between 2026-01-05 and 2026-01-09", (date(2026, 1, 5), date(2026, 1, 9)))],
)
def test_offline_date_understanding(question, expected):
    assert parse_range(question, TODAY) == expected


@pytest.mark.parametrize(
    "question, tool, fragment",
    [("Who was absent yesterday?", "attendance_on", "1 absent: Bilal"),
     ("How often did Bilal attend this week?", "person_history", "absent 2"),
     ("Who arrived after 9:00 this week?", "late_arrivals", "Bilal 2026-03-02 09:40"),
     ("Who has the lowest attendance this month?", "attendance_summary", "Bilal: 1/3"),
     ("How many people are enrolled?", "list_people", "2 enrolled")],
)
def test_offline_answers(tools, question, tool, fragment):
    reply = ask_offline(question, tools)
    assert reply.tool_calls == [tool] and fragment in reply.text


def block(kind, **values):
    return SimpleNamespace(type=kind, **values)


class FakeClient:
    """Replays scripted responses and records what was sent."""

    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        return self.responses.pop(0)


def reply(stop_reason, *content):
    return SimpleNamespace(stop_reason=stop_reason, content=list(content))


def test_claude_loop_runs_tools_and_returns_one_results_message(tools):
    calls = reply(
        "tool_use",
        block("thinking", thinking="", signature="s"),
        block("tool_use", id="a", name="attendance_on", input={"day": "2026-03-03"}),
        block("tool_use", id="b", name="person_history", input={"name": "Nobody"}),
    )
    client = FakeClient(calls, reply("end_turn", block("text", text="Bilal was absent.")))
    result = ask_claude("Who was absent?", tools, client)
    assert result.text == "Bilal was absent."
    assert result.tool_calls == ["attendance_on", "person_history"]
    first, second = client.requests
    assert first["model"] == "claude-opus-5-6" and first["fallbacks"] == "default"
    assert first["tools"] == exposed_tools(tools.settings) and "2026-03-04" in first["system"]
    assistant, results = second["messages"][1:]
    assert assistant["content"] == calls.content  # thinking passed back unchanged
    ok, failed = results["content"]
    assert json.loads(ok["content"])["absent"] == ["Bilal"] and not ok["is_error"]
    assert failed["is_error"] and failed["tool_use_id"] == "b"


@pytest.mark.parametrize(
    "stop_reason, expected",
    [("refusal", "declined"), ("max_tokens", "cut off"),
     ("schema_enforcement_failed", "unexpectedly")],
)
def test_claude_stop_reasons(tools, stop_reason, expected):
    client = FakeClient(reply(stop_reason, block("text", text="partial")))
    assert expected in ask_claude("q", tools, client).text


def test_claude_loop_is_bounded(tools):
    again = reply("tool_use", block("tool_use", id="a", name="list_people", input={}))
    client = FakeClient(*[again] * 3)
    assert "too many" in ask_claude("q", tools, client, max_turns=3).text


def test_answer_is_offline_unless_asked(tools, settings):
    assert answer("who is enrolled", settings).mode == "offline keyword router"
    with pytest.raises(ValueError):
        answer("   ", settings)


def test_mcp_server_exposes_only_read_tools(tools, settings):
    server = build_server(settings)

    async def run():
        listed = await server.list_tools()
        result = await server.call_tool("attendance_on", {"day": "2026-03-03"})
        return listed, result

    listed, result = asyncio.run(run())
    assert sorted(t.name for t in listed) == sorted(
        d["name"] for d in TOOL_DEFINITIONS if d["name"] not in INSIGHT_TOOLS)
    assert "Bilal" in result.content[0].text and not result.is_error


def test_guesses_about_people_reach_outside_models_only_when_switched_on(tools, settings,
                                                                        monkeypatch):
    listed = asyncio.run(build_server(settings).list_tools())
    assert not INSIGHT_TOOLS & {t.name for t in listed}
    # A model that asks for one anyway gets nothing.
    client = FakeClient(
        reply("tool_use", block("tool_use", id="a", name="absence_risk", input={})),
        reply("end_turn", block("text", text="ok")))
    ask_claude("Who will be away?", tools, client)
    assert not INSIGHT_TOOLS & {d["name"] for d in client.requests[0]["tools"]}
    refused = client.requests[1]["messages"][-1]["content"][0]
    assert refused["is_error"] and "not available" in refused["content"]

    monkeypatch.setenv("SA_ASSISTANT_INSIGHTS", "1")
    allowed = Settings(data_dir=settings.data_dir)
    assert exposed_tools(allowed) == TOOL_DEFINITIONS
    listed = asyncio.run(build_server(allowed).list_tools())
    assert INSIGHT_TOOLS <= {t.name for t in listed}


def test_mcp_errors_say_what_went_wrong(tools, settings):
    from mcp.server.mcpserver.exceptions import ToolError

    server = build_server(settings)
    with pytest.raises(ToolError, match="YYYY-MM-DD"):
        asyncio.run(server.call_tool("attendance_on", {"day": "yesterday"}))
    with pytest.raises(ToolError, match="Use list_people"):
        asyncio.run(server.call_tool("person_history", {"name": "Nobody"}))
