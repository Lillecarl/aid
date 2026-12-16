"""How a turn gets a typed answer: the schema a model is held to, and the `final_answer` tool where no API holds it.

An API's own schema setting beside tools is unsafe in general: a server that compiles the schema over the whole
response leaves a tool call unreachable, and the model answers at once with invented values that validate. Measured
2026-12-28 on DeepSeek behind OpenCode Zen, OpenCode Go and DeepInfra (0 of 9 requests called the tool);
arxiv.org/abs/2606.25605 has the same on vLLM and SGLang. So a transport says where its schema setting is safe
(`aid_agent.model.native_output`), and elsewhere the model must call a tool each step and answers by calling
`final_answer` (18 of 18 loops over 6 routes ended right).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from pydantic import TypeAdapter, create_model

from aid_agent.agent import Tool

if TYPE_CHECKING:
    from collections.abc import Container

    from pydantic import BaseModel, JsonValue

FINAL: Final = "final_answer"
ACCEPTED: Final = "Accepted."
TOO_EARLY: Final = (
    "Not accepted: the same response called other tools. Read their results, then call this again with the answer."
)
"""The answer was written before those results existed, so it may be made up."""
UNCALLED: Final = "Give the answer by calling `{name}`. Your reply above is not a valid answer: {error}"


@dataclass(frozen=True)
class Answer:
    """What `output_type` asks of a model: always an object, as OpenAI refuses any other root and DeepSeek answers one
    with whitespace (measured 2026-12-28)."""

    asked: Any  # A type form (`list[int]`, `A | B`), as `Agent.output_type` is.
    adapter: TypeAdapter[Any]
    wrapped: bool
    """An answer that is no object is asked for as `{"output": …}`."""

    @classmethod
    def of(cls, output_type: Any) -> Answer:
        adapter = TypeAdapter[Any](output_type)
        if adapter.json_schema().get("type") == "object":
            return cls(output_type, adapter, wrapped=False)
        wrapper: type[BaseModel] = create_model("Answer", output=(output_type, ...))
        return cls(wrapper, TypeAdapter[Any](wrapper), wrapped=True)

    def parse(self, text: str) -> Any:
        """The answer in `text`. Raises pydantic's `ValidationError`."""
        value = self.adapter.validate_json(text)
        return value.output if self.wrapped else value

    def schema(self) -> dict[str, JsonValue]:
        return self.adapter.json_schema()


def final_tool(answer: Answer, taken: Container[str]) -> Tool:
    """The tool the model answers through, under a name none of its other tools has. The loop takes its calls; `fn`
    never runs."""
    name = FINAL
    while name in taken:
        name += "_"
    return Tool(
        _never,
        name=name,
        description="Give the final answer. Call it once, by itself, when the work is done.",
        parameters=answer.schema(),
    )


async def _never(_arguments: dict[str, JsonValue]) -> None:
    raise RuntimeError("the loop answers this tool")
