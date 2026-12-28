"""The `decide` tool (#103): one request per item, asked for first, its spend in the turn's cost."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
import pytest

from aid.backends.native import open_native
from aid.decide import DEFAULT_MODEL, ENV_MODEL, MAX_ITEMS, decision_tools
from aid.plugins import ENV_PLUGINS_DIST
from aid.protocol import AidError, Usage
from aid.spec import NativeSpec, PermissionMode, Private
from aid_agent.agent import Agent
from aid_agent.messages import TextPart, ToolCallPart
from aid_models.decisions import Choice, Chosen, Decided, Probability, Unanswered, YesNo
from tests.test_agent_loop import Scripted
from tests.test_native_backend import backend

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import JsonValue

    from aid.protocol import SessionEvent
    from aid_models.decisions import Answer, Question

QUESTIONS = [
    {"name": "todo", "question": "Does it hold a TODO?"},
    {"name": "kind", "question": "What is it?", "options": {"code": "A program.", "prose": None}},
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Fake:
    """Says yes to an item naming TODO; fails on one naming BROKEN, leaves one naming ODD unanswered."""

    model_name = "fake/decider"

    def __init__(self) -> None:
        self.seen: list[tuple[JsonValue, Mapping[str, Question]]] = []
        self.closed = False

    async def decide(
        self, state: JsonValue, questions: Mapping[str, Question], settings: Mapping[str, JsonValue] | None = None
    ) -> Decided:
        self.seen.append((state, questions))
        text = json.dumps(state)
        if "BROKEN" in text:
            raise AidError("decision_failed", "400: no")
        answers: dict[str, Answer] = {
            "todo": Unanswered("refused") if "ODD" in text else Probability(0.91234 if "TODO" in text else 0.1),
            "kind": Chosen("code", {"code": 0.75, "prose": 0.25}),
        }
        return Decided(answers, 10, 1, 0.25)

    def host(self, settings: Mapping[str, JsonValue]) -> str:
        return "decide.test"

    async def aclose(self) -> None:
        self.closed = True


async def ask(
    root: Path, arguments: dict[str, Any], mode: PermissionMode = PermissionMode.ALLOW
) -> tuple[str, Fake, list[SessionEvent]]:
    """What the model reads back from one `decide` call."""
    fake = Fake()
    events: list[SessionEvent] = []

    async def emit(item: SessionEvent) -> None:
        events.append(item)

    async def opened(_name: str) -> Fake:
        return fake

    model = Scripted([[ToolCallPart("decide", arguments, "c1")], [TextPart("done")]])
    async with backend(root, Agent(model, toolsets=[decision_tools])) as session:
        session._coding.decider = opened  # pyright: ignore[reportPrivateUsage]
        session._coding.mode = mode  # pyright: ignore[reportPrivateUsage]
        await session.prompt("go", emit)
    [result] = [e.output for e in events if e.type == "tool_call" and e.status in ("completed", "failed")]
    assert result is not None
    return result, fake, events


def rows(text: str) -> dict[str, JsonValue]:
    return {row.pop("item"): row for row in map(json.loads, text.splitlines())}


async def test_each_item_gets_its_answers_and_the_turn_their_cost(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_text("# TODO: x")
    (tmp_path / "src/b.py").write_text("y = 1")
    (tmp_path / "src/c.txt").write_text("not matched")
    (tmp_path / "logo.bin").write_bytes(b"\xff\x00\xfe")
    text, fake, events = await ask(
        tmp_path,
        {
            "questions": QUESTIONS,
            "paths": ["src/b.py", "logo.bin", "gone.py", "../outside"],
            "glob": "src/**/*.py",
            "texts": ["BROKEN", "ODD"],
        },
    )
    found = rows(text)
    assert found["src/a.py"] == {"todo": 0.912, "kind": {"code": 0.75}}
    assert found["src/b.py"] == {"todo": 0.1, "kind": {"code": 0.75}}
    assert found["text 1"] == {"error": "400: no"}
    assert found["text 2"] == {"todo": {"unanswered": "refused"}, "kind": {"code": 0.75}}
    assert {name for name, row in found.items() if isinstance(row, dict) and "error" in row} == {
        "logo.bin",
        "gone.py",
        "../outside",
        "text 1",
    }
    assert len(fake.seen) == 4
    assert fake.closed
    assert fake.seen[0][1] == {
        "todo": YesNo("Does it hold a TODO?"),
        "kind": Choice("What is it?", {"code": "A program.", "prose": None}),
    }
    [usage] = [e for e in events if isinstance(e, Usage)]
    assert usage.cost is not None
    assert usage.cost.amount == pytest.approx(0.75)


async def test_nothing_is_sent_without_permission(tmp_path: Path) -> None:
    text, fake, _ = await ask(tmp_path, {"questions": QUESTIONS, "texts": ["x"]}, PermissionMode.DENY)
    assert text == "not allowed: nothing was sent"
    assert fake.seen == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"questions": [], "texts": ["x"]},
        {"questions": [QUESTIONS[0], QUESTIONS[0]], "texts": ["x"]},
        {"questions": [{"name": "a", "question": "?", "options": {"only": None}}], "texts": ["x"]},
        {"questions": QUESTIONS},
        {"questions": QUESTIONS, "texts": ["x"] * (MAX_ITEMS + 1)},
    ],
)
async def test_a_wrong_call_goes_back_unsent(tmp_path: Path, arguments: dict[str, Any]) -> None:
    _, fake, events = await ask(tmp_path, arguments)
    assert fake.seen == []
    assert any(e.type == "tool_call" and e.status == "failed" for e in events)


@pytest.mark.parametrize("hosts", [["127.0.0.1"], ["127.0.0.1", "openrouter.ai"]])
async def test_a_private_session_sends_only_to_its_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hosts: list[str]
) -> None:
    monkeypatch.setenv(ENV_PLUGINS_DIST, str(Path(__file__).parent.parent / "plugins"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.delenv(ENV_MODEL, raising=False)
    spec = NativeSpec(
        cwd=str(tmp_path),
        instructions="x",
        model="ollama/m",
        model_settings={"api_base": "http://127.0.0.1:1/v1"},
        tools=["decide"],
        private=Private(hosts=hosts),
    )
    async with open_native(spec, anyio.Path(tmp_path)) as session:
        assert "decide" in {tool.name for tool in session.session_tools()}
        opener = session._coding.decider  # pyright: ignore[reportPrivateUsage]
        assert opener is not None
        if "openrouter.ai" in hosts:
            await (await opener(DEFAULT_MODEL)).aclose()
        else:
            with pytest.raises(AidError, match="private_host"):
                await opener(DEFAULT_MODEL)
