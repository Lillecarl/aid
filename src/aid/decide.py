"""`aid.decision_tools`: the `decide` tool, a decision model's answers about many files or texts in one call (#103).

    agent = Agent("...", toolsets=[aid.coding_tools, aid.decision_tools])

An agent opts in, or a spec with `instructions` names it in its ceiling. Each item goes to the decision model by itself,
so an agent sorts hundreds of files without reading them into its own context. The content goes to a second provider,
so the tool asks as the session's mode says, once per call. The model is the operator's choice (`AID_DECISION_MODEL`, a
spec's `env` too), never the agent's argument: a role's model limits do not reach a tool. What it costs is added to the
turn's `Usage.cost`; other engines have no such way to count it, which is why it is native only.
"""

from __future__ import annotations

import json
import os
from pathlib import PurePath
from typing import TYPE_CHECKING, Final

import anyio
from pydantic import BaseModel, Field

from aid.coding import CODING, retrying, searched_files
from aid.protocol import AidError
from aid_agent.agent import RunContext, Tool, Toolset
from aid_models.decisions import Choice, Chosen, Probability, Unanswered, YesNo

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from pydantic import JsonValue
    from pyedit.session import EditSession  # pyright: ignore[reportMissingTypeStubs] -- annotated, no py.typed

    from aid.coding import Coding
    from aid_models.decisions import Answer, Decider, Question

ENV_MODEL: Final = "AID_DECISION_MODEL"
DEFAULT_MODEL: Final = "openrouter/~typesafe/jev-latest"
MAX_ITEMS: Final = 500
ITEM_CHARS: Final = 400_000
"""An item longer than this is not sent: Jev reads 262144 tokens."""
AT_ONCE: Final = 8


def decision_model() -> str:
    return os.environ.get(ENV_MODEL) or DEFAULT_MODEL


class Asked(BaseModel):
    """One question about each item."""

    name: str = Field(min_length=1, description="A short key for the answer.")
    question: str = Field(min_length=1, description="What to decide about the item, complete in itself.")
    options: dict[str, str | None] | None = Field(
        default=None, description="The possible answers, each with what it means (or null). Omit for a yes or no."
    )

    def typed(self) -> Question:
        return YesNo(self.question) if self.options is None else Choice(self.question, self.options)


def shown(answer: Answer) -> JsonValue:
    match answer:
        case Probability(yes=yes):
            return round(yes, 3)
        case Chosen(choice=choice, probabilities=probabilities):
            share = probabilities.get(choice)
            return choice if share is None else {choice: round(share, 3)}
        case Unanswered(reason=reason):
            return {"unanswered": reason}
        case _:
            raise TypeError(f"no question here is answered by {answer!r}")


def _matching(session: EditSession, root: Path, glob: str) -> list[str]:
    names = (file.relative_to(root).as_posix() for file in searched_files(session, root))
    return sorted(name for name in names if PurePath(name).full_match(glob))


async def _content(coding: Coding, path: str) -> str:
    target = coding.resolve(path)
    content = await coding.edit(lambda session: session.read(target))
    if isinstance(content, bytes):
        raise AidError("binary", f"{path} is no text")
    return content


async def _items(coding: Coding, paths: list[str], glob: str | None, texts: list[str]) -> dict[str, str | AidError]:
    """Each item's text by its name; the reason where it has none."""
    root = coding.cwd.resolve()
    matched = [] if glob is None else await coding.edit(lambda session: _matching(session, root, glob))
    names = list(dict.fromkeys([*paths, *matched]))
    if len(names) + len(texts) > MAX_ITEMS:
        raise AidError("too_many", f"{len(names) + len(texts)} items; one call takes {MAX_ITEMS}")
    items: dict[str, str | AidError] = {}
    for name in names:
        try:
            items[name] = await _content(coding, name)
        except (AidError, OSError, ValueError) as error:
            items[name] = error if isinstance(error, AidError) else AidError("unreadable", str(error))
    items |= {f"text {number}": text for number, text in enumerate(texts, 1)}
    return {
        name: AidError("too_long", f"{len(text)} characters; an item takes {ITEM_CHARS}")
        if isinstance(text, str) and len(text) > ITEM_CHARS
        else text
        for name, text in items.items()
    }


async def _judge(
    decider: Decider, coding: Coding, items: Mapping[str, str], questions: Mapping[str, Question]
) -> dict[str, dict[str, JsonValue]]:
    found: dict[str, dict[str, JsonValue]] = {}
    limit = anyio.CapacityLimiter(AT_ONCE)

    async def one(name: str, text: str) -> None:
        async with limit:
            try:
                decided = await decider.decide({"item": name, "content": text}, questions)
            except AidError as error:
                found[name] = {"error": error.message}
                return
        # As each answer lands: a cancelled call has spent what it spent.
        if decided.cost is not None and coding.spend is not None:
            coding.spend(decided.cost)
        found[name] = {key: shown(answer) for key, answer in decided.answers.items()}

    async with anyio.create_task_group() as tg:
        for name, text in items.items():
            tg.start_soon(one, name, text)
    return found


async def decide(
    ctx: RunContext,
    questions: list[Asked],
    paths: list[str] | None = None,
    glob: str | None = None,
    texts: list[str] | None = None,
) -> str:
    """Ask a small, fast decision model the same questions about each of many files or texts, without reading them
    yourself: sort, filter or flag, then read the few that matter. It sees one item at a time and nothing else, so put
    all it needs in the question. It answers yes or no, or picks an option; it explains nothing and can be wrong.

    `paths` are files, `glob` (`src/**/*.py`) adds those matching it relative to your working directory, less gitignored
    ones; `texts` are judged as given. Returns one JSON object per item: a yes-or-no answer is the probability of yes, a
    choice the option with its probability."""
    coding = CODING.get()
    if coding.decider is None:
        raise AidError("no_decider", "this session has no decision model")
    if len({asked.name for asked in questions}) != len(questions) or not questions:
        raise AidError("bad_questions", "ask at least one question, each under a name of its own")
    if any(asked.options is not None and len(asked.options) < 2 for asked in questions):
        raise AidError("bad_questions", "a choice needs two options or more")
    items = await _items(coding, paths or [], glob, texts or [])
    if not items:
        raise AidError("no_items", "nothing to judge: give paths, a glob that matches files, or texts")
    readable = {name: text for name, text in items.items() if isinstance(text, str)}
    model = decision_model()
    verdict = await coding.permit(
        ctx.tool_call_id,
        tool_name=decide.__name__,
        title=f"send {len(readable)} items ({sum(map(len, readable.values()))} characters) to {model}",
        input={"questions": [asked.model_dump(mode="json") for asked in questions], "items": list(readable)},
        remember=f"decide with {model}",
    )
    if not verdict.allowed:
        return verdict.refusal("nothing was sent")
    decider = await coding.decider(model)
    try:
        found = await _judge(decider, coding, readable, {asked.name: asked.typed() for asked in questions})
    finally:
        with anyio.CancelScope(shield=True):
            await decider.aclose()
    unread = {name: {"error": text.message} for name, text in items.items() if isinstance(text, AidError)}
    return "\n".join(json.dumps({"item": name, **(found | unread)[name]}, ensure_ascii=False) for name in items)


decision_tools: Toolset = Toolset([Tool(retrying(decide), kind="read", asks=True)])
