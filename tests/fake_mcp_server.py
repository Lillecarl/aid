"""A stdio MCP server for tests, written to the wire by hand so that every byte aid reads is known.

Tools: `echo` (text back), `picture` (a PNG and a text), `broken` (`isError`), `dotted.name` (a name model APIs
refuse), `push` (answers, then pushes its `content` as a `notifications/claude/channel` event), `die` (exits
without answering), `hang` (never answers, and answers what follows). `FAKE_MCP_CHANNEL=1` declares `claude/channel`; `FAKE_MCP_LOG` names a file each call's name
and arguments are appended to, `FAKE_MCP_PIDS` one each start's pid is. `FAKE_MCP_PUSH` is pushed unasked, a second
after the tools are listed."""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
from pathlib import Path
from typing import cast

PNG = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c63f8cfc0f01f0005000201a5f6d46b0000000049454e44ae426082"
    )
).decode()


def tool(name: str, description: str, properties: dict[str, object] | None = None) -> dict[str, object]:
    return {"name": name, "description": description, "inputSchema": {"type": "object", "properties": properties or {}}}


TOOLS = [
    tool("echo", "Answers its text.", {"text": {"type": "string"}}),
    tool("picture", "Answers a picture."),
    tool("broken", "Always fails."),
    tool("dotted.name", "A name with a dot."),
    tool("push", "Pushes a channel event.", {"content": {"type": "string"}}),
    tool("die", "Exits."),
    tool("hang", "Never answers."),
]


_writing = threading.Lock()


def send(message: dict[str, object]) -> None:
    with _writing:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        sys.stdout.flush()


def push(content: str) -> None:
    meta = {"user": "carl", "bad key": "dropped"}
    send({"method": "notifications/claude/channel", "params": {"content": content, "meta": meta}})


def call(name: str, arguments: dict[str, object]) -> dict[str, object]:
    match name:
        case "echo":
            return {"content": [{"type": "text", "text": str(arguments.get("text", ""))}]}
        case "picture":
            return {
                "content": [
                    {"type": "text", "text": "a dot"},
                    {"type": "image", "data": PNG, "mimeType": "image/png"},
                    {"type": "image", "data": PNG, "mimeType": "image/png"},
                ]
            }
        case "broken":
            return {"content": [{"type": "text", "text": "it broke"}], "isError": True}
        case "dotted.name":
            return {"content": [{"type": "text", "text": "dotted"}]}
        case "push":
            return {"content": [{"type": "text", "text": "pushed"}]}
        case _:
            raise ValueError(name)


def main() -> None:
    channel = os.environ.get("FAKE_MCP_CHANNEL") == "1"
    log = os.environ.get("FAKE_MCP_LOG")
    if pids := os.environ.get("FAKE_MCP_PIDS"):
        with Path(pids).open("a") as file:
            file.write(f"{os.getpid()}\n")
    for raw in sys.stdin:
        message = cast(dict[str, object], json.loads(raw))
        ident, method = message.get("id"), message.get("method")
        params = cast(dict[str, object], message.get("params") or {})
        name = str(params.get("name", ""))
        arguments = cast(dict[str, object], params.get("arguments") or {})
        if ident is None:
            continue
        match method:
            case "initialize":
                capabilities: dict[str, object] = {"tools": {}}
                if channel:
                    capabilities["experimental"] = {"claude/channel": {}}
                result: dict[str, object] = {
                    "protocolVersion": params["protocolVersion"],
                    "capabilities": capabilities,
                    "serverInfo": {"name": "fake", "version": "1"},
                }
            case "tools/list":
                result = {"tools": TOOLS}
            case "tools/call":
                if log:
                    with Path(log).open("a") as file:
                        file.write(json.dumps([name, arguments]) + "\n")
                if name == "die":
                    sys.exit(3)
                if name == "hang":
                    continue
                result = call(name, arguments)
            case _:
                result = {}
        send({"id": ident, "result": result})
        if method == "tools/call" and name == "push":
            push(str(arguments["content"]))
        if method == "tools/list" and (later := os.environ.get("FAKE_MCP_PUSH")):
            threading.Timer(1, push, [later]).start()


if __name__ == "__main__":
    main()
