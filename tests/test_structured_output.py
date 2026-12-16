"""Typed answers (#99): the strict schema, which transports hold an answer beside tools, and the `final_answer` tool
where none does."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import httpx2
import pytest
from pydantic import AnyUrl, BaseModel, Field, TypeAdapter, ValidationError

from aid.discovery import discover
from aid.providers import resolve
from aid.slots import Slotted
from aid_agent.agent import Tool
from aid_agent.loop import Turn, run
from aid_agent.messages import (
    ModelRequest,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from aid_agent.model import ModelInfo, native_output
from aid_agent.output import ACCEPTED, FINAL, TOO_EARLY, Answer
from aid_models import wire
from aid_models.strict import is_open, strict_schema
from tests.test_agent_loop import Scripted

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import JsonValue

    from aid_agent.events import TextDelta, ThoughtDelta, ToolCall
    from aid_agent.model import Transport

PLUGINS = Path(__file__).parent.parent / "plugins"


class Part(BaseModel):
    code: Literal["zx-1", "zx-2"]
    grams: int
    note: str | None = None


class Report(BaseModel):
    parts: list[Part]


class Cat(BaseModel):
    kind: Literal["cat"] = "cat"


class Dog(BaseModel):
    kind: Literal["dog"] = "dog"


class Everything(BaseModel):
    pet: Annotated[Cat | Dog, Field(discriminator="kind", description="whose")]
    first: Cat = Field(description="described beside its $ref")
    size: int = Field(default=3, ge=1)
    link: AnyUrl
    tags: set[str]


class Tree(BaseModel):
    children: list[Tree]


def objects(schema: JsonValue) -> list[dict[str, Any]]:
    if isinstance(schema, list):
        return [found for item in schema for found in objects(item)]
    if not isinstance(schema, dict):
        return []
    inner = [found for value in schema.values() for found in objects(value)]
    return [schema, *inner] if schema.get("type") == "object" else inner


def test_a_strict_schema_closes_objects_and_drops_what_openai_refuses() -> None:
    schema = strict_schema(TypeAdapter(Everything).json_schema())
    assert schema is not None
    for item in objects(schema):
        assert item["additionalProperties"] is False
        assert item["required"] == list(item["properties"])
    text = json.dumps(schema)
    for refused in ('"oneOf"', '"discriminator"', '"default"', '"uniqueItems": true', '"format": "uri"'):
        assert refused not in text
    fields: Any = schema["properties"]
    assert fields["first"] == {"anyOf": [{"$ref": "#/$defs/Cat"}], "description": "described beside its $ref"}
    assert len(fields["pet"]["anyOf"]) == 2
    assert fields["size"]["minimum"] == 1
    assert "format: uri" in fields["link"]["description"]


@pytest.mark.parametrize("kind", [dict[str, int], Any, tuple[int, str], list[Any]], ids=str)
def test_what_strict_mode_cannot_express(kind: Any) -> None:
    assert strict_schema(TypeAdapter(kind).json_schema()) is None


def test_open_objects() -> None:
    assert is_open(TypeAdapter(dict[str, int]).json_schema())
    assert is_open(TypeAdapter(list[dict[str, int]]).json_schema())
    assert not is_open(TypeAdapter(Everything).json_schema())


@pytest.mark.parametrize(
    ("kind", "text", "value"),
    [
        (bool, '{"output": true}', True),
        (list[str], '{"output": ["a"]}', ["a"]),
        (Cat | Dog, '{"output": {"kind": "dog"}}', Dog()),
        (Tree, '{"output": {"children": []}}', Tree(children=[])),
        (Cat, '{"kind": "cat"}', Cat()),
    ],
    ids=["bool", "list", "union", "recursive", "object"],
)
def test_every_answer_is_asked_for_as_an_object(kind: Any, text: str, value: object) -> None:
    answer = Answer.of(kind)
    assert answer.schema()["type"] == "object"
    assert answer.parse(text) == value


async def weigh(code: str) -> int:
    """The weight in grams of a part."""
    return {"zx-1": 40, "zx-2": 7}[code]


class NoSchema(Scripted):
    """A server whose schema setting would cut off its tools."""

    def native_output(self, schema: JsonValue, tools: bool) -> bool:
        return not tools


def call(name: str, call_id: str, **arguments: object) -> ToolCallPart:
    return ToolCallPart(name, json.dumps(arguments), call_id)


REPORT = {"parts": [{"code": "zx-1", "grams": 40}, {"code": "zx-2", "grams": 7}]}


async def ask(answers: list[Sequence[TextPart | ToolCallPart]], **options: Any) -> tuple[NoSchema, Turn, list[Any]]:
    model = NoSchema(answers)
    events: list[TextDelta | ThoughtDelta | ToolCall] = []

    async def emit(event: TextDelta | ThoughtDelta | ToolCall) -> None:
        events.append(event)

    turn = await run(
        model, [], [UserPromptPart("weigh them")], tools=[Tool(weigh)], output_type=Report, emit=emit, **options
    )
    return model, turn, events


async def test_the_model_works_then_answers_through_the_final_tool() -> None:
    """The final tool is offered, required and accepted, and no event shows it: the answer streams as text."""
    model, turn, events = await ask(
        [[call("weigh", "a", code="zx-1"), call("weigh", "b", code="zx-2")], [call(FINAL, "c", **REPORT)]]
    )
    assert turn.output == Report.model_validate(REPORT)
    assert turn.stop_reason == "end_turn"
    for info in model.infos:
        assert [tool.name for tool in info.tools] == ["weigh", FINAL]
        assert (info.must_call, info.output_type) == (True, str)
    assert FINAL not in [event.tool for event in events if event.type == "tool_call"]
    assert json.loads(events[-1].text) == REPORT
    # Answered in the history: a provider refuses a call without its result in the next turn.
    assert turn.messages[-1].parts == [ToolReturnPart(FINAL, ACCEPTED, "c")]


async def test_an_answer_beside_other_calls_waits_for_their_results() -> None:
    made_up = {"parts": [{"code": "zx-1", "grams": 999}]}
    model, turn, _ = await ask(
        [[call(FINAL, "a", **made_up), call("weigh", "b", code="zx-1")], [call(FINAL, "c", **REPORT)]]
    )
    assert turn.output == Report.model_validate(REPORT)
    returned = {p.tool_call_id: p.content for m in model.seen[1] for p in m.parts if isinstance(p, ToolReturnPart)}
    assert returned == {"a": TOO_EARLY, "b": 40}


async def test_a_wrong_answer_goes_back_until_the_retries_run_out() -> None:
    wrong = {"parts": "none"}
    model, turn, _ = await ask([[call(FINAL, "a", **wrong)], [TextPart("40 and 7")], [call(FINAL, "b", **REPORT)]])
    assert turn.output == Report.model_validate(REPORT)
    first, second = model.seen[1][-1].parts[0], model.seen[2][-1].parts[0]
    assert isinstance(first, RetryPromptPart)
    assert (first.tool_name, first.tool_call_id) == (FINAL, "a")
    assert isinstance(second, RetryPromptPart)
    assert FINAL in str(second.content)
    with pytest.raises(ValidationError):
        await ask([[call(FINAL, "a", **wrong)], [call(FINAL, "b", **wrong)]], output_retries=1)


async def test_a_valid_answer_as_text_is_taken() -> None:
    """A server may ignore the demand for a call."""
    _, turn, _ = await ask([[TextPart(json.dumps(REPORT))]])
    assert turn.output == Report.model_validate(REPORT)


async def test_the_final_tool_yields_its_name() -> None:
    async def final_answer() -> str:
        return "the agent's own"

    model = NoSchema([[call(f"{FINAL}_", "a", output=True)]])
    turn = await run(model, [], [UserPromptPart("?")], tools=[Tool(final_answer)], output_type=bool)
    assert turn.output is True
    assert [tool.name for tool in model.infos[0].tools] == [FINAL, f"{FINAL}_"]


async def test_the_next_turn_opens_over_the_answered_call() -> None:
    _, turn, _ = await ask([[call(FINAL, "a", **REPORT)]])
    model = NoSchema([[call(FINAL, "b", **REPORT)]])
    await run(model, turn.messages, [UserPromptPart("again")], tools=[Tool(weigh)], output_type=Report)
    calls = [p.tool_call_id for m in model.seen[0] for p in m.parts if isinstance(p, ToolCallPart)]
    returns = [p.tool_call_id for m in model.seen[0] for p in m.parts if isinstance(p, ToolReturnPart)]
    assert calls == returns == ["a"]


CLOSED = Answer.of(Report).schema()
OPEN = Answer.of(dict[str, int]).schema()


@pytest.mark.parametrize(
    ("name", "beside_tools", "holds_open"),
    [
        ("openai/gpt-test", True, True),
        ("anthropic/claude-test", True, False),
        ("google/gemini-3.1-flash-lite", False, True),
        ("deepseek/deepseek-flash", False, True),
        ("openrouter/anthropic/claude-test", True, True),
        ("openrouter/~openai/gpt-latest", True, True),
        ("openrouter/openai/gpt-oss-120b", False, True),
        ("openrouter/google/gemini-3.1-flash-lite", False, True),
        ("openrouter/deepseek/deepseek-v4-flash", False, True),
    ],
)
async def test_where_a_schema_is_safe_beside_tools(name: str, beside_tools: bool, holds_open: bool) -> None:
    model = await transport(name)
    for asked in (model, Slotted(model, "host.test")):
        assert native_output(asked, CLOSED, True) is beside_tools
        assert native_output(asked, CLOSED, False)
        assert native_output(asked, OPEN, False) is holds_open


async def transport(name: str) -> Transport:
    return await resolve(name, discover([PLUGINS], only=["openrouter", "deepseek"]).model_providers)


async def sent(monkeypatch: pytest.MonkeyPatch, name: str, info: ModelInfo) -> dict[str, Any]:
    """The body of one request; the server's empty answer does not matter."""
    bodies: list[dict[str, Any]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=b"data: [DONE]\n\n")

    def make_client(**kwargs: Any) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(handle), **kwargs)

    monkeypatch.setattr(wire, "client", make_client)
    model = await transport(name)
    info.settings = {"api_key": "k", "max_retries": 0, **info.settings}
    try:
        async for _ in model.stream([ModelRequest(parts=[UserPromptPart("go")])], info):
            pass
    except Exception:
        pass
    finally:
        await model.aclose()
    [body] = bodies
    return body


async def test_chat_completions_says_strict_either_way(monkeypatch: pytest.MonkeyPatch) -> None:
    held = await sent(monkeypatch, "deepseek/deepseek-flash", ModelInfo(output_type=Report))
    assert held["response_format"]["json_schema"]["strict"] is True
    assert held["response_format"]["json_schema"]["schema"] == strict_schema(CLOSED)
    open_ = await sent(monkeypatch, "deepseek/deepseek-flash", ModelInfo(output_type=dict[str, int]))
    assert open_["response_format"]["json_schema"] == {"name": "output", "schema": OPEN, "strict": False}


async def test_responses_says_strict_and_keeps_the_text_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    body = await sent(
        monkeypatch, "openai/gpt-test", ModelInfo(output_type=Report, settings={"text": {"verbosity": "low"}})
    )
    assert body["text"]["verbosity"] == "low"
    assert body["text"]["format"]["strict"] is True


async def test_openrouter_asks_only_hosts_that_hold_the_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    name = "openrouter/vendor/model"
    assert "provider" not in await sent(monkeypatch, name, ModelInfo())
    settings: dict[str, JsonValue] = {"provider": {"sort": "price"}}
    typed = await sent(monkeypatch, name, ModelInfo(output_type=Report, settings=settings))
    assert typed["provider"] == {"require_parameters": True, "sort": "price"}
    settings = {"provider": {"require_parameters": False}}
    typed = await sent(monkeypatch, name, ModelInfo(output_type=Report, settings=settings))
    assert typed["provider"] == {"require_parameters": False}


async def test_every_wire_can_demand_a_call(monkeypatch: pytest.MonkeyPatch) -> None:
    def info(**settings: JsonValue) -> ModelInfo:
        return ModelInfo(tools=[Tool(weigh)], must_call=True, settings=settings)

    assert (await sent(monkeypatch, "deepseek/deepseek-flash", info()))["tool_choice"] == "required"
    assert (await sent(monkeypatch, "deepseek/deepseek-flash", info(tool_choice="auto")))["tool_choice"] == "auto"
    assert (await sent(monkeypatch, "openai/gpt-test", info()))["tool_choice"] == "required"
    assert (await sent(monkeypatch, "anthropic/claude-test", info()))["tool_choice"] == {"type": "any"}
    google = await sent(monkeypatch, "google/gemini-3.1-flash-lite", info())
    assert google["toolConfig"] == {"functionCallingConfig": {"mode": "ANY"}}
