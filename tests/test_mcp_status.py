"""#88: a claude-sdk session's MCP servers, as its running Claude reports them, and reconnecting one."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import anyio
import pytest

import aid
from aid.protocol import AidError, McpServers, McpServerState
from aid.spec import ClaudeSdkSpec
from tests.conftest import py_spec
from tests.test_claude_sdk import FAKE_CLAUDE

if TYPE_CHECKING:
    from pathlib import Path

    from aid.paths import Paths

TIMEOUT = 30


async def test_the_status_comes_from_the_running_claude(daemon: Paths, tmp_path: Path) -> None:
    fake = tmp_path / "claude"
    fake.write_text(FAKE_CLAUDE)
    fake.chmod(0o755)
    stdin_log = tmp_path / "stdin.log"
    env = {
        "FAKE_CLAUDE_ARGV": str(tmp_path / "argv.log"),
        "FAKE_CLAUDE_STDIN": str(stdin_log),
        "FAKE_CLAUDE_MODE": "persist",
    }
    spec = ClaudeSdkSpec(cwd=str(tmp_path), model="opus", command=[str(fake)], env=env)
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("sdk", spec)
            stopped = await session.mcp_status()
            with pytest.raises(AidError) as not_running:
                await session.reconnect_mcp("broken")
            assert not (tmp_path / "argv.log").exists()  # Asking started no Claude.
            await session.run("one")
            running = await session.mcp_status()
            await session.reconnect_mcp("broken")
            native = await client.create("native", py_spec(tmp_path, "agents:echo"))
            await native.run("start")
            serverless = await native.mcp_status()
    assert stopped == McpServers(running=False)
    assert not_running.value.code == "not_running"
    assert running.servers[0] == McpServerState(name="fake", status="connected", tools=["ping"])
    assert [s.status for s in running.servers] == ["connected", "failed"]
    sent = [json.loads(line) for line in stdin_log.read_text().splitlines() if '"mcp_reconnect"' in line]
    assert [line["request"]["serverName"] for line in sent] == ["broken"]
    assert serverless == McpServers(running=True)  # A native session reports its own servers (#91): none here.
