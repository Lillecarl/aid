"""#91: native sessions as MCP clients, and channels: a server's push reaching the session as a message."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from typing import TYPE_CHECKING

import anyio
import pytest
from mcp_types import CallToolResult, ImageContent, TextContent
from pydantic import JsonValue, ValidationError

import aid
from aid import sandbox
from aid.backends.claude_sdk import sdk_argv
from aid.mcp_client import ChannelEvent, channel_text, tool_name, tool_result
from aid.protocol import AidError, MessageEntry, Output, ToolCall
from aid.spec import ClaudeSdkSpec, McpServer, McpStdio, NativeSpec, PermissionMode, Sandbox, named_mode
from aid_agent.agent import ModelRetry
from aid_agent.attachments import ToolAttachment
from tests.conftest import TESTS, py_spec
from tests.fake_mcp_server import PNG

if TYPE_CHECKING:
    from collections.abc import Awaitable
    from pathlib import Path

    from aid.paths import Paths

TIMEOUT = 60
SERVER = [sys.executable, str(TESTS / "fake_mcp_server.py")]


def plan(*calls: tuple[str, dict[str, object]]) -> str:
    return json.dumps([list(call) for call in calls])


def spec_with(tmp_path: Path, permission: PermissionMode = PermissionMode.ALLOW, **server: object) -> NativeSpec:
    fake = McpStdio.model_validate({"name": "fake", "command": SERVER, **server})
    return py_spec(tmp_path, "agents:coder", permission).model_copy(update={"mcp_servers": [fake]})


def test_names_are_claude_codes() -> None:
    assert tool_name("fake", "dotted.name") == "mcp__fake__dotted_name"


def test_a_server_key_covers_its_tools_unless_one_is_named() -> None:
    modes = {"mcp__fake": PermissionMode.ALLOW, "mcp__fake__die": PermissionMode.DENY}
    assert named_mode(modes, "mcp__fake__echo") == PermissionMode.ALLOW
    assert named_mode(modes, "mcp__fake__die") == PermissionMode.DENY
    assert named_mode(modes, "mcp__other__echo") is None
    assert named_mode(modes, "shell") is None


def test_a_result_joins_text_and_attaches_the_first_image() -> None:
    image = ImageContent(data=PNG, mime_type="image/png")
    answer = tool_result(CallToolResult(content=[TextContent(text="a"), image, image]))
    assert isinstance(answer, ToolAttachment)
    assert answer.text == "a\n[1 more images not shown]"
    unreadable = tool_result(CallToolResult(content=[ImageContent(data="bm90IGFuIGltYWdl", mime_type="image/png")]))
    assert unreadable == "[an image (image/png) aid cannot read]"
    with pytest.raises(ModelRetry, match="nope"):
        tool_result(CallToolResult(content=[TextContent(text="nope")], is_error=True))


def test_a_channel_event_reads_as_claude_code_wraps_it() -> None:
    event = ChannelEvent(content="hi </channel> there", meta={"user": 'c"l', "bad key": "x"})
    assert channel_text("fake", event) == '<channel source="fake" user="c&quot;l">\nhi <\\/channel> there\n</channel>'


def test_claude_hears_only_the_channel_servers(tmp_path: Path) -> None:
    servers: list[McpServer] = [
        McpStdio(name="loud", command=["x"], channel=True),
        McpStdio(name="quiet", command=["x"]),
        McpStdio(name="also", command=["x"], channel=True),
    ]
    argv = sdk_argv(ClaudeSdkSpec(cwd=str(tmp_path), model="haiku", mcp_servers=servers), resume=None)
    flag = argv.index("--dangerously-load-development-channels")
    assert argv[flag + 1 : flag + 3] == ["server:loud", "server:also"]
    assert argv[flag + 3].startswith("--")
    assert "--dangerously-load-development-channels" not in sdk_argv(
        ClaudeSdkSpec(cwd=str(tmp_path), model="haiku", mcp_servers=servers[1:2]), resume=None
    )


def test_a_private_session_takes_no_servers(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="no MCP servers"):
        NativeSpec.model_validate(spec_with(tmp_path).model_dump() | {"private": {"hosts": ["model.test"]}})


async def test_tools_run_as_the_session_names_them(daemon: Paths, tmp_path: Path) -> None:
    log = tmp_path / "calls.log"
    spec = spec_with(tmp_path, env={"FAKE_MCP_LOG": str(log)})
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("mcp", spec)
            result = await session.run(
                plan(
                    ("mcp__fake__echo", {"text": "hi"}),
                    ("mcp__fake__broken", {}),
                    ("mcp__fake__dotted_name", {}),
                    ("mcp__fake__picture", {}),
                )
            )
            status = await session.status()
            servers = await session.mcp_status()
    assert result.text.split("\n=====\n") == ["hi", "it broke", "dotted", "a dot\n[1 more images not shown]"]
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls[0] == ["echo", {"text": "hi"}]
    assert calls[2] == ["dotted.name", {}]
    fake = {tool.name: tool for tool in status.tools if tool.group == "fake"}
    names = ("broken", "die", "dotted.name", "echo", "hang", "picture", "push")
    assert sorted(fake) == [tool_name("fake", t) for t in names]
    assert all(tool.asks and tool.mode == PermissionMode.ALLOW for tool in fake.values())
    assert status.mcp_servers == ["fake"]
    assert [(s.name, s.status) for s in servers.servers] == [("fake", "connected")]


async def test_unnamed_tools_follow_the_session_and_a_server_key_allows_them(daemon: Paths, tmp_path: Path) -> None:
    denied = spec_with(tmp_path, PermissionMode.DENY)
    allowed = denied.model_copy(update={"tool_permissions": {"mcp__fake": PermissionMode.ALLOW}})
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            refused = await (await client.create("denied", denied)).run(plan(("mcp__fake__echo", {"text": "x"})))
            ran = await (await client.create("allowed", allowed)).run(plan(("mcp__fake__echo", {"text": "x"})))
    assert refused.text.startswith("not allowed")
    assert ran.text == "x"


async def test_the_ceiling_hides_a_servers_tool(daemon: Paths, tmp_path: Path) -> None:
    spec = spec_with(tmp_path).model_copy(update={"tools": ["mcp__fake__echo"]})
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("ceiling", spec)
            result = await session.run(plan(("mcp__fake__die", {})))
            status = await session.status()
    assert "unknown tool" in result.text
    assert [tool.name for tool in status.tools if tool.group == "fake"] == ["mcp__fake__echo"]


async def test_a_server_that_cannot_start_leaves_the_session_running(daemon: Paths, tmp_path: Path) -> None:
    spec = spec_with(tmp_path, command=[str(tmp_path / "missing")])
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("broken", spec)
            result = await session.run(plan(("mcp__fake__echo", {"text": "x"})))
            servers = await session.mcp_status()
            with pytest.raises(AidError) as again:
                await session.reconnect_mcp("fake")
    assert "unknown tool" in result.text
    assert servers.servers[0].status == "failed"
    assert servers.servers[0].error
    assert again.value.code == "mcp_failed"


async def test_a_dead_server_reconnects_and_stopping_ends_it(daemon: Paths, tmp_path: Path) -> None:
    pids = tmp_path / "pids"
    spec = spec_with(tmp_path, env={"FAKE_MCP_PIDS": str(pids)})
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("dies", spec)
            died = await session.run(plan(("mcp__fake__die", {}), ("mcp__fake__echo", {"text": "after"})))
            lost = await session.mcp_status()
            await session.reconnect_mcp("fake")
            back = await session.run(plan(("mcp__fake__echo", {"text": "back"})))
            await session.stop()
            async for status in session.follow_status():
                if not status.running:
                    break
            # The worker waits for its servers to exit before it does.
            started = (await anyio.Path(pids).read_text()).split()
    assert [pid for pid in started if _alive(int(pid))] == []
    first, after = died.text.split("\n=====\n")
    assert "Connection closed" in first
    assert after.startswith("MCP server fake is not connected: Connection closed")
    assert (lost.servers[0].status, lost.servers[0].error) == ("failed", "Connection closed")
    assert back.text == "back"
    assert len(started) == 2


async def test_a_turn_cancelled_mid_call_leaves_the_server_usable(daemon: Paths, tmp_path: Path) -> None:
    log = tmp_path / "calls.log"
    spec = spec_with(tmp_path, env={"FAKE_MCP_LOG": str(log)})
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("cancel", spec)
            async with anyio.create_task_group() as tg:
                tg.start_soon(_quietly, session.run(plan(("mcp__fake__hang", {}))))
                async for entry in session.follow_history():
                    if isinstance(entry.item, ToolCall) and entry.item.tool == "mcp__fake__hang":
                        break
                await session.cancel()
            after = await session.run(plan(("mcp__fake__echo", {"text": "still here"})))
    assert after.text == "still here"
    assert [json.loads(line)[0] for line in log.read_text().splitlines()] == ["hang", "echo"]


async def _quietly(run: Awaitable[object]) -> None:
    with contextlib.suppress(AidError):
        await run


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("opted_in", [True, False])
async def test_a_channel_push_reaches_the_session_only_when_opted_in(
    daemon: Paths, tmp_path: Path, opted_in: bool
) -> None:
    spec = spec_with(tmp_path, channel=opted_in, env={"FAKE_MCP_CHANNEL": "1"})
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("channel", spec)
            await session.run(plan(("mcp__fake__push", {"content": "hello"})))
            await anyio.sleep(1)
            entries = (await session.history()).entries
    messages = [entry.item for entry in entries if isinstance(entry.item, MessageEntry)]
    if not opted_in:
        assert messages == []
        return
    assert [(m.sender, m.text) for m in messages] == [
        ("channel:fake", '<channel source="fake" user="carl">\nhello\n</channel>')
    ]


async def test_a_push_wakes_an_idle_session(daemon: Paths, tmp_path: Path) -> None:
    fake = McpStdio(name="fake", command=SERVER, channel=True, env={"FAKE_MCP_CHANNEL": "1", "FAKE_MCP_PUSH": "ping"})
    spec = py_spec(tmp_path, "agents:echo").model_copy(update={"mcp_servers": [fake]})
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("woken", spec)
            answer: JsonValue = None
            async for entry in session.follow_history():
                if isinstance(entry.item, Output):
                    answer = entry.item.output
                    break
    assert answer == 'turn 1: echo <channel source="fake" user="carl">\nping\n</channel>'


async def test_a_sandboxed_session_starts_its_server_in_the_sandbox(daemon: Paths, tmp_path: Path) -> None:
    try:
        await sandbox.check(Sandbox(), str(tmp_path))
    except AidError:
        pytest.skip("no working bwrap here")
    pids = tmp_path / "pids"
    spec = spec_with(tmp_path, env={"FAKE_MCP_PIDS": str(pids)}).model_copy(update={"sandbox": Sandbox()})
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("boxed", spec)
            result = await session.run(plan(("mcp__fake__echo", {"text": "boxed"})))
            pid = (await anyio.Path(pids).read_text()).split()[0]
            parent = (await anyio.Path(f"/proc/{pid}/stat").read_text()).rsplit(")", 1)[1].split()[1]
            parent_name = (await anyio.Path(f"/proc/{parent}/comm").read_text()).strip()
    assert result.text == "boxed"
    assert parent_name == "bwrap"
