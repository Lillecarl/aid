"""Decision models (#101): what the request carries, how answers come back, and that nothing unclear reads as one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import httpx2
import pytest

from aid.discovery import discover
from aid.protocol import AidError
from aid.providers import decider
from aid_models.decisions import (
    Choice,
    Chosen,
    Decided,
    Extract,
    Probability,
    Score,
    Scored,
    Unanswered,
    Value,
    YesNo,
    read,
)
from aid_models.transport import check_host
from tests.test_embedding import serve

if TYPE_CHECKING:
    from pydantic import JsonValue

    from aid_models.decisions import Decider, Question

PLUGINS = Path(__file__).parent.parent / "plugins"
JEV = "openrouter/~typesafe/jev-latest"
SAFE = YesNo("Is it safe?", true="It only reads.")
VERDICT = Choice("What now?", {"allow": "harmless", "deny": None})
RISK = Score("How risky?", ["none", "some", "much"])
OWNER = Extract("Who owns it?")


async def openrouter(name: str = JEV, **settings: JsonValue) -> Decider:
    return await decider(name, discover([PLUGINS], only=["openrouter"]).model_providers, settings=settings)


async def test_typed_questions_get_typed_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """The response is Jev's own shape, as measured."""
    answered: JsonValue = {
        "model": "typesafe/jev-1.16-20261216",
        "answers": {
            "safe": {"type": "noul", "noul": 0.83},
            "verdict": {
                "type": "choice",
                "choice": "allow",
                "probabilities": {"allow": 0.93, "deny": 0.07},
                "confidence": 0.89,
            },
            "risk": {"type": "score", "score": 0.4, "legend": {"0": "none"}, "probabilities": {"0": 0.6, "1": 0.4}},
            "owner": {"type": "extract_text", "value": None, "p_null": 0.9},
        },
        "usage": {"input_tokens": 354, "output_tokens": 57, "cost": 0.000007434, "is_byok": False},
    }
    seen = serve(monkeypatch, lambda _: httpx2.Response(200, json=answered))
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    model = await openrouter()
    try:
        questions: dict[str, Question] = {"safe": SAFE, "verdict": VERDICT, "risk": RISK, "owner": OWNER}
        decided = await model.decide({"command": "ls"}, questions)
        nothing = await model.decide("x", {})
        check_host(model, {}, ["openrouter.ai"])
    finally:
        await model.aclose()
    assert decided == Decided(
        {
            "safe": Probability(0.83),
            "verdict": Chosen("allow", {"allow": 0.93, "deny": 0.07}, 0.89),
            "risk": Scored(0.4, {"0": 0.6, "1": 0.4}),
            "owner": Value(None),
        },
        354,
        57,
        0.000007434,
    )
    assert (nothing, len(seen)) == (Decided({}), 1)
    assert str(seen[0].url) == "https://openrouter.ai/api/v1/decisions"
    assert seen[0].headers["authorization"] == "Bearer k"
    assert json.loads(seen[0].content) == {
        "model": "~typesafe/jev-latest",
        "state": {"command": "ls"},
        "questions": {
            "safe": {"type": "noul", "instructions": "Is it safe?", "criteria": {"true": "It only reads."}},
            "verdict": {
                "type": "choice",
                "instructions": "What now?",
                "criteria": {"allow": "harmless", "deny": None},
            },
            "risk": {"type": "score", "instructions": "How risky?", "criteria": ["none", "some", "much"]},
            "owner": {"type": "extract_text", "instructions": "Who owns it?"},
        },
    }


@pytest.mark.parametrize(
    ("question", "raw"),
    [
        (SAFE, None),
        (SAFE, {"type": "refusal"}),
        (SAFE, {"type": "noul"}),
        (SAFE, {"type": "noul", "noul": 1.5}),
        (SAFE, {"type": "noul", "noul": "nan"}),
        (SAFE, {"type": "choice", "choice": "allow"}),
        (VERDICT, {"type": "choice", "choice": "maybe"}),
        (VERDICT, {"type": "choice"}),
        (RISK, {"type": "score", "score": 3}),
        (RISK, {"type": "score", "score": "high"}),
        (RISK, ["score"]),
    ],
)
def test_what_is_no_answer(question: Question, raw: JsonValue) -> None:
    assert isinstance(read(question, raw), Unanswered)


@pytest.mark.parametrize(
    ("status", "body", "code"),
    [
        (401, {"error": {"message": "invalid key"}}, "bad_credentials"),
        (400, {"error": {"message": "does not accept multi_extract_number"}}, "decision_failed"),
        (503, {"error": {"message": "busy"}}, "model_unavailable"),
        (200, {"answers": "none"}, "bad_decision"),
    ],
    ids=["key", "refused", "busy", "malformed"],
)
async def test_failures_are_named(monkeypatch: pytest.MonkeyPatch, status: int, body: JsonValue, code: str) -> None:
    serve(monkeypatch, lambda _: httpx2.Response(status, json=body))
    model = await openrouter(api_key="k", max_retries=0)
    try:
        with pytest.raises(AidError) as refused:
            await model.decide("x", {"safe": SAFE})
    finally:
        await model.aclose()
    assert refused.value.code == code


@pytest.mark.parametrize("name", ["deepseek/deepseek-flash", "openai/gpt-test"])
async def test_a_prefix_without_deciders_refuses(name: str) -> None:
    with pytest.raises(AidError) as refused:
        await decider(name, discover([PLUGINS], only=["deepseek"]).model_providers)
    assert refused.value.code == "no_decider"
