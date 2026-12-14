from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from aid.protocol import TextDelta, ThoughtDelta, ToolCall, ToolDiff
from aid.transcript import TranscriptEntry, items_from_entry

if TYPE_CHECKING:
    from pydantic import JsonValue

    from aid.protocol import SessionEvent


def assistant(block: dict[str, JsonValue], stop_reason: str = "tool_use") -> dict[str, JsonValue]:
    return {"type": "assistant", "message": {"id": "msg_1", "stop_reason": stop_reason, "content": [block]}}


def tool_result(tool_use_id: str, result: dict[str, JsonValue]) -> dict[str, JsonValue]:
    block: dict[str, JsonValue] = {"type": "tool_result", "tool_use_id": tool_use_id}
    return {"type": "user", "toolUseResult": result, "message": {"content": [block]}}


@pytest.mark.parametrize(
    ("entry", "items"),
    [
        (assistant({"type": "text", "text": "hi"}, "end_turn"), [TextDelta(text="hi")]),
        (assistant({"type": "thinking", "thinking": "hmm"}), [ThoughtDelta(text="hmm")]),
        (
            assistant({"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "ls"}}),
            [
                ToolCall(
                    tool_call_id="toolu_1",
                    tool="Bash",
                    title="Bash",
                    kind="execute",
                    status="in_progress",
                    input={"command": "ls"},
                )
            ],
        ),
        (
            assistant({"type": "tool_use", "id": "toolu_4", "name": "Read", "input": {"file_path": "/a.py"}}),
            [
                ToolCall(
                    tool_call_id="toolu_4",
                    tool="Read",
                    title="Read",
                    kind="read",
                    status="in_progress",
                    input={"file_path": "/a.py"},
                    paths=["/a.py"],
                )
            ],
        ),
        (
            tool_result(
                "toolu_5", {"filePath": "/a.py", "oldString": "x = 1", "newString": "x = 2", "originalFile": "big"}
            ),
            [
                ToolCall(
                    tool_call_id="toolu_5", status="completed", diffs=[ToolDiff(path="/a.py", old="x = 1", new="x = 2")]
                )
            ],
        ),
        (
            tool_result("toolu_6", {"type": "create", "filePath": "/b.py", "content": "new", "originalFile": None}),
            [ToolCall(tool_call_id="toolu_6", status="completed", diffs=[ToolDiff(path="/b.py", old=None, new="new")])],
        ),
        (
            tool_result("toolu_7", {"type": "update", "filePath": "/b.py", "content": "two", "originalFile": "one"}),
            [
                ToolCall(
                    tool_call_id="toolu_7", status="completed", diffs=[ToolDiff(path="/b.py", old="one", new="two")]
                )
            ],
        ),
        (
            {
                "type": "user",
                "toolUseResult": {},
                "message": {"content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}]},
            },
            [ToolCall(tool_call_id="toolu_1", status="completed", output="ok")],
        ),
        (
            {
                "type": "user",
                "toolUseResult": {},
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_3",
                            "content": [
                                {"type": "text", "text": "a"},
                                {"type": "image"},
                                {"type": "text", "text": "b"},
                            ],
                        }
                    ]
                },
            },
            [ToolCall(tool_call_id="toolu_3", status="completed", output="a\nb")],
        ),
        (
            {
                "type": "user",
                "toolUseResult": "Error",
                "message": {"content": [{"type": "tool_result", "tool_use_id": "toolu_2", "is_error": True}]},
            },
            [ToolCall(tool_call_id="toolu_2", status="failed")],
        ),
        ({"type": "user", "message": {"content": "a prompt"}}, []),
        ({"type": "system", "subtype": "stop_hook_summary"}, []),
        ({**assistant({"type": "text", "text": "sub"}), "isSidechain": True}, []),
        ({"type": "attachment"}, []),
    ],
)
def test_items_from_entry(entry: dict[str, JsonValue], items: list[SessionEvent]) -> None:
    assert items_from_entry(TranscriptEntry.model_validate(entry)) == items
