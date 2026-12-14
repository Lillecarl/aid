"""Claude Code's conversation entries as aid events: the `user` and `assistant` lines of `claude -p`'s stream-json,
which are shaped as its transcript's entries. Claude Code's internal format, not an API; checked against 2.1.283 and
rechecked on 2.1.310 (live, Haiku). What this module relies on:

- `assistant` entries carry one content block each (`text`, `thinking`, `tool_use`), written when the block
  completes.
- A `user` entry with `toolUseResult` carries the `tool_result` blocks.
- `toolUseResult` for Edit: `filePath`, `oldString`, `newString`; for Write: `type` create|update, `filePath`,
  `content`, `originalFile`; for Read: `file.filePath`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from aid.protocol import TextDelta, ThoughtDelta, ToolCall, ToolDiff, clip, to_json
from aid.tools import tool_paths

if TYPE_CHECKING:
    from aid.protocol import SessionEvent


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class _ResultBlock(_Lenient):
    type: str = ""
    text: str = ""


class _Block(_Lenient):
    type: str = ""
    text: str = ""
    thinking: str = ""
    id: str = ""
    name: str | None = None
    tool_use_id: str = ""
    is_error: bool = False
    input: JsonValue = None
    """A `tool_use` block's arguments."""
    content: str | list[_ResultBlock] | None = None
    """A `tool_result` block's result."""

    def result_text(self) -> str | None:
        if isinstance(self.content, list):
            return "\n".join(b.text for b in self.content if b.type == "text" and b.text) or None
        return self.content


class _Message(_Lenient):
    content: str | list[_Block] = ""

    def text(self) -> str:
        return self.content if isinstance(self.content, str) else "".join(b.text for b in self.content)


class TranscriptEntry(_Lenient):
    """One line of a Claude Code transcript, as far as aid reads it; Claude's stream-json carries the same shape."""

    type: str = ""
    subtype: str | None = None
    is_sidechain: bool = Field(False, alias="isSidechain")
    message: _Message = Field(default_factory=_Message)
    tool_use_result: JsonValue = Field(None, alias="toolUseResult")


class _ToolResult(_Lenient):
    """The fields of a `toolUseResult` that say which file changed and how."""

    type: str = ""
    file_path: str = Field("", alias="filePath")
    old_string: str | None = Field(None, alias="oldString")
    new_string: str | None = Field(None, alias="newString")
    content: str | None = None
    original_file: str | None = Field(None, alias="originalFile")


# Claude Code's tool names to ACP's tool kinds, which the web UI already reads.
TOOL_KINDS: Final = {
    "Read": "read",
    "Edit": "edit",
    "MultiEdit": "edit",
    "Write": "edit",
    "NotebookEdit": "edit",
    "Bash": "execute",
    "Grep": "search",
    "Glob": "search",
    "WebFetch": "fetch",
    "WebSearch": "fetch",
    "Task": "think",
    "Agent": "think",
}


def tool_diffs(result: JsonValue) -> list[ToolDiff]:
    """An Edit's or Write's change. The strings are the edit's own, never the whole file an Edit changed."""
    if not isinstance(result, dict):
        return []
    try:
        found = _ToolResult.model_validate(result)
    except ValidationError:
        return []
    if not found.file_path:
        return []
    if found.old_string is not None and found.new_string is not None:
        return [ToolDiff(path=found.file_path, old=clip(found.old_string), new=clip(found.new_string))]
    if found.type in ("create", "update") and found.content is not None:
        old = None if found.type == "create" or found.original_file is None else clip(found.original_file)
        return [ToolDiff(path=found.file_path, old=old, new=clip(found.content))]
    return []


def items_from_entry(entry: TranscriptEntry) -> list[SessionEvent]:
    if entry.is_sidechain:
        return []
    blocks = entry.message.content if isinstance(entry.message.content, list) else []
    match entry.type:
        case "assistant":
            items: list[SessionEvent] = []
            for block in blocks:
                if block.type == "text" and block.text:
                    items.append(TextDelta(text=block.text))
                elif block.type == "thinking" and block.thinking:
                    items.append(ThoughtDelta(text=block.thinking))
                elif block.type == "tool_use":
                    items.append(
                        ToolCall(
                            tool_call_id=block.id,
                            tool=block.name,
                            title=block.name,
                            kind=TOOL_KINDS.get(block.name or "", "other"),
                            status="in_progress",
                            input=to_json(block.input),
                            paths=tool_paths(block.input),
                        )
                    )
            return items
        case "user" if "tool_use_result" in entry.model_fields_set:
            results = [b for b in blocks if b.type == "tool_result"]
            # One toolUseResult per entry: it belongs to a block only when the entry has one.
            diffs = tool_diffs(entry.tool_use_result) if len(results) == 1 else []
            return [
                ToolCall(
                    tool_call_id=b.tool_use_id,
                    status="failed" if b.is_error else "completed",
                    output=clip(text) if (text := b.result_text()) else None,
                    diffs=diffs,
                )
                for b in results
            ]
        case _:
            return []
