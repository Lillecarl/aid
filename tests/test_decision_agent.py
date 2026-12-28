"""Agents on a decision model (#102): which answers become questions, what is refused, and that spend is counted."""

from __future__ import annotations

import json
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import httpx2
import pytest
from pydantic import BaseModel, Field, TypeAdapter

from aid.discovery import discover
from aid.protocol import AidError, ModelEntry, Usage
from aid.providers import resolve
from aid.slots import Slotted
from aid_agent.agent import Agent
from aid_agent.decision import NOT_DECIDABLE, UNDECIDED, DecisionModel, questions
from aid_agent.output import Answer
from aid_models.decisions import Choice, YesNo
from tests.test_embedding import serve
from tests.test_native_backend import backend

if TYPE_CHECKING:
    from pydantic import JsonValue

    from aid.protocol import SessionEvent

PLUGINS = Path(__file__).parent.parent / "plugins"
JEV = "openrouter/typesafe/jev-9"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenRouter's list as the day's cache holds it."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    path = tmp_path / "cache" / "aid" / "models" / "openrouter.json"
    path.parent.mkdir(parents=True)
    entries = [ModelEntry(id="typesafe/jev-9", decides=True), ModelEntry(id="vendor/chat")]
    path.write_bytes(TypeAdapter(list[ModelEntry]).dump_json(entries))


class Team(StrEnum):
    PAYMENTS = "payments"
    ACCOUNT = "account"


class Size(IntEnum):
    SMALL = 1
    LARGE = 2


class Ticket(BaseModel):
    defect: bool = Field(description="Is it a defect?")
    team: Team
    size: Size = Field(description="How big?")
    urgent: float = Field(ge=0, le=1, description="Is it urgent?")
    action: (
        Annotated[Literal["fix"], Field(description="Change the code.")]
        | Annotated[Literal["wait"], Field(description="Do nothing.")]
    )


class Reasoned(BaseModel):
    safe: bool
    reason: str


class Nested(BaseModel):
    ticket: Ticket


class Maybe(BaseModel):
    safe: bool | None


def asked(kind: Any) -> dict[str, YesNo | Choice]:
    return {name: field.question for name, field in questions(Answer.of(kind).schema()).items()}


def test_each_field_is_a_question() -> None:
    assert asked(Ticket) == {
        "defect": YesNo("Is it a defect?"),
        "team": Choice("`team`, as the instructions define it.", {"payments": None, "account": None}),
        "size": Choice("How big?", {"1": None, "2": None}),
        "urgent": YesNo("Is it urgent?"),
        "action": Choice(
            "`action`, as the instructions define it.", {"fix": "Change the code.", "wait": "Do nothing."}
        ),
    }
    assert asked(bool) == {"output": YesNo("`output`, as the instructions define it.")}
    assert asked(Literal["a", "b"]) == {
        "output": Choice("`output`, as the instructions define it.", {"a": None, "b": None})
    }


@pytest.mark.parametrize("kind", [Reasoned, Nested, Maybe, int, float, list[bool], dict[str, bool], Literal[1, "1"]])
def test_what_no_decision_model_answers(kind: Any) -> None:
    with pytest.raises(AidError) as caught:
        asked(kind)
    assert caught.value.code == NOT_DECIDABLE


def answers(**changed: JsonValue) -> dict[str, JsonValue]:
    return {
        "defect": {"type": "noul", "noul": 0.9},
        "team": {"type": "choice", "choice": "payments", "probabilities": {"account": 0.2, "payments": 0.8}},
        "size": {"type": "choice", "choice": "2"},
        "urgent": {"type": "noul", "noul": 0.25},
        "action": {"type": "choice", "choice": "fix"},
        **changed,
    }


async def ask(
    tmp_path: Path, agent: Agent, *, slotted: bool = False
) -> tuple[JsonValue | AidError, list[SessionEvent]]:
    seen: list[SessionEvent] = []

    async def emit(item: SessionEvent) -> None:
        seen.append(item)

    assert isinstance(agent.model, str)
    transport = await resolve(agent.model, discover([PLUGINS], only=["openrouter"]).model_providers)
    assert isinstance(transport, DecisionModel)
    if slotted:
        assert Slotted(transport, "openrouter.ai").native_output({}, tools=True)
    async with backend(tmp_path, agent, transport=transport) as session:
        try:
            return (await session.prompt("Pay is broken", emit)).output, seen
        except AidError as error:
            return error, seen


async def test_a_turn_is_one_request_priced_by_the_provider(
    tmp_path: Path, listed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage: JsonValue = {"input_tokens": 70, "output_tokens": 4, "cost": 0.0021}
    seen = serve(monkeypatch, lambda _: httpx2.Response(200, json={"answers": answers(), "usage": usage}))
    agent = Agent(JEV, "Sort tickets.", output_type=Ticket, model_settings={"api_key": "mine"})
    output, events = await ask(tmp_path, agent, slotted=True)
    assert output == {"defect": True, "team": "payments", "size": 2, "urgent": 0.25, "action": "fix"}
    [request] = seen
    assert str(request.url) == "https://openrouter.ai/api/v1/decisions"
    assert request.headers["authorization"] == "Bearer mine"
    body = json.loads(request.content)
    assert body["model"] == "typesafe/jev-9"
    assert body["state"][0] == {"role": "system", "content": "Sort tickets."}
    assert body["state"][1] == {"role": "user", "content": "Pay is broken"}
    [counted] = [item for item in events if isinstance(item, Usage)]
    assert counted.cost is not None
    assert (counted.input_tokens, counted.cost.amount) == (70, 0.0021)
    [thought] = [item.text for item in events if item.type == "thought"]
    assert thought == "defect: yes 0.90\nteam: payments 0.80, account 0.20\nurgent: yes 0.25"


async def test_an_unanswered_question_ends_the_turn_paid_and_unrepeated(
    tmp_path: Path, listed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = answers(defect={"type": "refusal"})
    seen = serve(monkeypatch, lambda _: httpx2.Response(200, json={"answers": refused, "usage": {"cost": 0.5}}))
    error, events = await ask(tmp_path, Agent(JEV, output_type=Ticket))
    assert isinstance(error, AidError)
    assert (error.code, len(seen)) == (UNDECIDED, 1)
    assert "defect" in error.message
    [counted] = [item for item in events if isinstance(item, Usage)]
    assert counted.cost is not None
    assert counted.cost.amount == 0.5


def look() -> str:
    """Look."""
    return "x"


@pytest.mark.parametrize(
    "agent", [Agent(JEV), Agent(JEV, output_type=Reasoned), Agent(JEV, output_type=Ticket, tools=[look])]
)
async def test_an_agent_it_cannot_run_sends_nothing(
    tmp_path: Path, listed: None, monkeypatch: pytest.MonkeyPatch, agent: Agent
) -> None:
    seen = serve(monkeypatch, lambda _: httpx2.Response(500))
    error, _ = await ask(tmp_path, agent)
    assert isinstance(error, AidError)
    assert (error.code, seen) == (NOT_DECIDABLE, [])


async def test_which_models_are_decision_models(listed: None) -> None:
    providers = discover([PLUGINS], only=["openrouter"]).model_providers
    found = {
        name: isinstance(await resolve(f"openrouter/{name}", providers), DecisionModel)
        for name in ("typesafe/jev-9", "typesafe/jev-9:free", "vendor/chat", "vendor/unlisted")
    }
    assert found == {
        "typesafe/jev-9": True,
        "typesafe/jev-9:free": True,
        "vendor/chat": False,
        "vendor/unlisted": False,
    }
