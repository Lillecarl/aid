"""Decision models (#101): content and typed questions → one typed answer each, with probabilities and no text.

The wire is OpenRouter's `POST /decisions`, which serves TypeSafe's Jev and every other decision model it lists
(`output_modalities=decisions`); its chat endpoint refuses them. Measured 2026-12-28 on `~typesafe/jev-latest` and
`baseten/joey-1`. `aid.providers.decider` resolves a `provider/model` name through the plugin claiming its prefix
(`ModelProvider.decider`). Deciders run where their caller runs, never in the daemon; a private caller checks
`host()` first (`aid_models.transport.check_host`).

Which question types a model takes differs by host: one it lacks is a 400 naming those it has (`decision_failed`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal, Protocol

import httpx2
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from aid_models import chat_api, prices, wire
from aid_models.errors import AidError
from aid_models.transport import client_key, model_answer, split_name

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from aid_models.transport import ClientKey, Provider

TIMEOUT: Final = 120.0

type ValueKind = Literal["text", "number", "date", "time", "datetime", "duration"]


@dataclass(frozen=True)
class YesNo:
    """Is it so? Answered by a `Probability`."""

    instructions: str
    true: str | None = None
    """When the answer is yes, if `instructions` leave it open; `false` likewise."""
    false: str | None = None

    def asked(self) -> dict[str, JsonValue]:
        asked: dict[str, JsonValue] = {"type": "noul", "instructions": self.instructions}
        given = {"true": self.true, "false": self.false}
        if criteria := {key: text for key, text in given.items() if text is not None}:
            asked["criteria"] = dict[str, JsonValue](criteria)
        return asked


@dataclass(frozen=True)
class Choice:
    """Which one of `options`? Answered by a `Chosen`."""

    instructions: str
    options: Mapping[str, str | None]
    """Each option's key and what it means; None where the key says it."""

    def asked(self) -> dict[str, JsonValue]:
        return {"type": "choice", "instructions": self.instructions, "criteria": {**self.options}}


@dataclass(frozen=True)
class Score:
    """How much, on a scale of described levels? Answered by a `Scored`."""

    instructions: str
    levels: Sequence[str]
    """Lowest first."""

    def asked(self) -> dict[str, JsonValue]:
        return {"type": "score", "instructions": self.instructions, "criteria": [*self.levels]}


@dataclass(frozen=True)
class Extract:
    """A value the content states. Answered by a `Value`. Few models take it, and fewer beside the other questions."""

    instructions: str
    kind: ValueKind = "text"
    many: bool = False
    """Every such value, as a list: `text`, `number` or `date` only."""

    def asked(self) -> dict[str, JsonValue]:
        return {"type": f"{'multi_' if self.many else ''}extract_{self.kind}", "instructions": self.instructions}


type Question = YesNo | Choice | Score | Extract


@dataclass(frozen=True)
class Probability:
    yes: float


@dataclass(frozen=True)
class Chosen:
    choice: str
    probabilities: Mapping[str, float]
    """By option; empty when the provider gives none."""
    confidence: float | None = None


@dataclass(frozen=True)
class Scored:
    score: float
    """Expected level, from 0; between two when the model wavers."""
    probabilities: Mapping[str, float]
    """By level's index; empty when the provider gives none."""
    confidence: float | None = None


@dataclass(frozen=True)
class Value:
    value: JsonValue
    """None: the content states none."""
    confidence: float | None = None


@dataclass(frozen=True)
class Unanswered:
    """Refused, left out, or not an answer to what was asked. Never a no: a gate that gets one stays shut."""

    reason: str


type Answer = Probability | Chosen | Scored | Value | Unanswered


@dataclass(frozen=True)
class Decided:
    answers: dict[str, Answer]
    """One per question, by its key."""
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = None
    """The provider's own cost, else the input at models.dev's price; None when neither is known."""


class Decider(Protocol):
    model_name: str

    async def decide(
        self, state: JsonValue, questions: Mapping[str, Question], settings: Mapping[str, JsonValue] | None = None
    ) -> Decided:
        """`state`: the content judged, a text or a JSON object or array. `settings` go over the decider's own."""
        ...

    def host(self, settings: Mapping[str, JsonValue]) -> str: ...
    async def aclose(self) -> None: ...


class _Answer(BaseModel):
    """Every answer type's fields in one: `read` takes those of the type asked for."""

    kind: str = Field(alias="type")
    noul: float | None = None
    choice: str | None = None
    score: float | None = None
    value: JsonValue = None
    probabilities: dict[str, float] = {}
    confidence: float | None = None


class _Usage(BaseModel):
    model_config = ConfigDict(extra="allow")
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = None


class DecisionsAnswer(BaseModel):
    answers: dict[str, JsonValue]
    usage: _Usage | None = None


def read(question: Question, raw: JsonValue) -> Answer:
    """The answer to `question` in one entry of the response."""
    if raw is None:
        return Unanswered("no answer")
    try:
        answer = _Answer.model_validate(raw)
    except ValidationError as error:
        return Unanswered(f"unreadable: {error.errors()[0]['msg']}")
    if answer.kind == "refusal":
        return Unanswered("the provider refused the question")
    if answer.kind != question.asked()["type"]:
        return Unanswered(f"answered as {answer.kind!r}")
    match question:
        case YesNo():
            if answer.noul is not None and 0 <= answer.noul <= 1:
                return Probability(answer.noul)
        case Choice():
            if answer.choice is not None and answer.choice in question.options:
                return Chosen(answer.choice, answer.probabilities, answer.confidence)
        case Score():
            if answer.score is not None and math.isfinite(answer.score) and 0 <= answer.score < len(question.levels):
                return Scored(answer.score, answer.probabilities, answer.confidence)
        case Extract():
            return Value(answer.value, answer.confidence)
    return Unanswered("the answer is none of those possible")


@dataclass
class DecisionsClient:
    """`POST <base>/decisions`: `{model, state, questions}` → an answer per question."""

    model_name: str
    provider: Provider
    settings: Mapping[str, JsonValue] = field(default_factory=dict[str, "JsonValue"])
    """`api_key`, `api_base`, `max_retries`, as a chat model's `model_settings`."""
    _http: httpx2.AsyncClient | None = field(default=None, repr=False, compare=False)

    def _key(self, settings: Mapping[str, JsonValue]) -> ClientKey:
        provider = self.provider
        return client_key(self.model_name, settings, provider.key_env, provider.base_url, local=provider.local)

    def host(self, settings: Mapping[str, JsonValue]) -> str:
        return httpx2.URL(chat_api.url(self._key({**self.settings, **settings}).base_url, "decisions")).host

    async def decide(
        self, state: JsonValue, questions: Mapping[str, Question], settings: Mapping[str, JsonValue] | None = None
    ) -> Decided:
        if not questions:
            return Decided({})
        key = self._key({**self.settings, **(settings or {})})
        if self._http is None:
            self._http = wire.client(timeout=TIMEOUT)
        asked: dict[str, JsonValue] = {
            "model": split_name(self.model_name)[1],
            "state": state,
            "questions": {name: question.asked() for name, question in questions.items()},
        }
        body = await model_answer(
            self.model_name,
            self._http,
            chat_api.url(key.base_url, "decisions"),
            json.dumps(asked).encode(),
            {"authorization": f"Bearer {key.api_key}", **self.provider.headers},
            TIMEOUT,
            key.max_retries,
            "decision_failed",
        )
        try:
            answer = DecisionsAnswer.model_validate_json(body)
        except ValidationError as error:
            raise AidError("bad_decision", f"{self.model_name}: {error}") from error
        usage = answer.usage or _Usage()
        return Decided(
            {name: read(question, answer.answers.get(name)) for name, question in questions.items()},
            usage.input_tokens,
            usage.output_tokens,
            await prices.input_cost(self.model_name, usage.input_tokens, usage.cost),
        )

    async def aclose(self) -> None:
        http, self._http = self._http, None
        if http is not None:
            await http.aclose()
