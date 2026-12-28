"""Agents on a decision model (#102): each field of the agent's typed answer is one question about the conversation.

A decision model (`aid_models.decisions`) writes no text and calls no tool, so an agent runs on one only with an
`output_type` made of what such models answer, and with no tools. Anything else is refused before a request
(`not_decidable`). The answer comes back as the JSON the loop validates, as any model's typed answer does:

- `bool` → yes or no: true from a probability of one half;
- `float` with `ge=0, le=1` → the probability itself, for a caller with a threshold of its own;
- a `Literal`, an enum, or a union of single `Literal`s each with a `Field(description=…)` → one of the options.

A field's description is its question; without one its name is, and the instructions say what it means. The conversation
goes as chat messages, instructions first (measured 2026-12-28 on Jev 1.16 and Clef 2: as good as instructions in the
question). How sure the model was of each answer streams as a thought. No text field: no decision model tried takes a
question for one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

from pydantic import TypeAdapter

from aid_agent.messages import AttachmentPart, TextPart, ThinkingPart
from aid_agent.model import RequestUsage, StreamDelta, collect, wire_messages
from aid_models.decisions import Choice, Chosen, Probability, Unanswered, YesNo
from aid_models.errors import AidError
from aid_models.transport import ModelUnavailable

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping

    from pydantic import JsonValue

    from aid_agent.messages import ModelMessage, ModelResponse
    from aid_agent.model import ModelInfo
    from aid_models.decisions import Answer, Decider

NOT_DECIDABLE: Final = "not_decidable"
UNDECIDED: Final = "undecided"
YES: Final = 0.5
ANSWERS: Final = "a decision model answers bool, Literal, enum and 0-to-1 float fields"


@dataclass(frozen=True)
class Asked:
    """One field as a question, and how its answer reads as the field's JSON value."""

    question: YesNo | Choice
    options: Mapping[str, JsonValue]
    """A choice's value by its option's key; empty for a yes or no."""
    graded: bool = False
    """The field takes the probability of a yes."""

    def value(self, answer: Answer) -> JsonValue:
        match answer:
            case Probability(yes=yes):
                return yes if self.graded else yes >= YES
            case Chosen(choice=choice):
                return self.options[choice]
            case _:
                raise TypeError(f"{answer!r} answers no {self.question!r}")


def _options(schema: Mapping[str, JsonValue]) -> dict[JsonValue, str | None] | None:
    """The values `schema` allows, each with what it means; None where it lists none."""
    if "const" in schema:
        meaning = schema.get("description")
        return {cast("str | int", schema["const"]): meaning if isinstance(meaning, str) else None}
    if isinstance(values := schema.get("enum"), list):
        return dict.fromkeys(cast("list[JsonValue]", values))
    if not isinstance(members := schema.get("anyOf"), list):
        return None
    found: dict[JsonValue, str | None] = {}
    for member in members:
        if not isinstance(member, dict) or (options := _options(member)) is None:
            return None
        found |= options
    return found


def questions(schema: Mapping[str, JsonValue]) -> dict[str, Asked]:
    """The questions an answer of `schema`, an object's JSON Schema, asks for. Raises `AidError` naming the first
    field no decision model answers."""
    definitions = cast("dict[str, dict[str, JsonValue]]", schema.get("$defs") or {})
    fields = cast("dict[str, dict[str, JsonValue]]", schema.get("properties") or {})
    if not fields:
        raise AidError(NOT_DECIDABLE, f"the agent's output type has no named fields; {ANSWERS}")
    asked: dict[str, Asked] = {}
    for name, field in fields.items():
        if isinstance(reference := field.get("$ref"), str):
            field = {**definitions[reference.rpartition("/")[2]], **field}
        said = field.get("description")
        text = said if isinstance(said, str) else f"`{name}`, as the instructions define it."
        kind = field.get("type")
        if (options := _options(field)) is not None and all(isinstance(value, str | int) for value in options):
            # A key per value: JSON's own spelling where the value is no string.
            keys = {value if isinstance(value, str) else json.dumps(value): value for value in options}
            if len(keys) == len(options):
                asked[name] = Asked(Choice(text, {key: options[value] for key, value in keys.items()}), keys)
                continue
        if kind == "boolean":
            asked[name] = Asked(YesNo(text), {})
        elif kind == "number" and (field.get("minimum"), field.get("maximum")) == (0, 1):
            asked[name] = Asked(YesNo(text), {}, graded=True)
        else:
            raise AidError(NOT_DECIDABLE, f"field {name!r} is none of those: {ANSWERS}")
    return asked


def confidence(answers: Mapping[str, Answer]) -> str:
    """How sure the model was, a line per field."""
    lines: list[str] = []
    for name, answer in answers.items():
        match answer:
            case Probability(yes=yes):
                lines.append(f"{name}: yes {yes:.2f}")
            case Chosen(probabilities=probabilities) if probabilities:
                ranked = sorted(probabilities.items(), key=lambda item: -item[1])
                lines.append(f"{name}: " + ", ".join(f"{key} {share:.2f}" for key, share in ranked))
            case _:
                pass
    return "\n".join(lines)


class DecisionModel:
    """A `Transport` over a `Decider`, which it owns: one request, one answer to every question."""

    cache_reads_in_prompt = False

    def __init__(self, decider: Decider) -> None:
        self.model_name = decider.model_name
        self._decider = decider

    def native_output(self, schema: JsonValue, tools: bool) -> bool:
        """Always: there is no other way it answers, and `stream` says what it cannot do."""
        return True

    def host(self, settings: Mapping[str, JsonValue]) -> str:
        return self._decider.host(settings)

    async def aclose(self) -> None:
        await self._decider.aclose()

    async def stream(self, messages: list[ModelMessage], info: ModelInfo) -> AsyncGenerator[StreamDelta]:
        if info.output_type is str:
            raise AidError(NOT_DECIDABLE, f"{self.model_name} writes no text: {ANSWERS}")
        if info.tools:
            names = ", ".join(tool.name for tool in info.tools)
            raise AidError(
                NOT_DECIDABLE, f"{self.model_name} calls no tools; run the agent with an empty ceiling: {names}"
            )
        if any(isinstance(part, AttachmentPart) for message in messages for part in message.parts):
            raise AidError("attachments_unsupported", f"{self.model_name}: aid sends a decision model text only")
        schema: dict[str, Any] = TypeAdapter(info.output_type).json_schema()
        asked = questions(schema)
        state = cast("JsonValue", wire_messages(messages, reasoning=False))
        try:
            decided = await self._decider.decide(
                state, {name: field.question for name, field in asked.items()}, info.settings
            )
        except AidError as error:
            if error.code == "model_unavailable":
                raise ModelUnavailable(error.message) from error
            raise
        # Before the answers are looked at: a refusal is paid for too.
        yield StreamDelta(usage=RequestUsage(decided.input_tokens, decided.output_tokens, cost=decided.cost))
        missing = {name: answer.reason for name, answer in decided.answers.items() if isinstance(answer, Unanswered)}
        if missing:
            # Asked again, it reads the same content: no retry.
            raise AidError(UNDECIDED, f"{self.model_name} left unanswered: {missing}")
        if sure := confidence(decided.answers):
            yield StreamDelta(0, ThinkingPart(sure))
        values = {name: field.value(decided.answers[name]) for name, field in asked.items()}
        yield StreamDelta(1, TextPart(json.dumps(values)))

    async def request(self, messages: list[ModelMessage], info: ModelInfo) -> ModelResponse:
        return await collect(self, messages, info)
