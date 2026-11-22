from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import pytest

import aid
from aid.backends import claude_sdk, native
from aid.daemon import Daemon
from aid.paths import ENV_STATE_DIR
from aid.plugins import ENV_PLUGINS_PATH
from aid.protocol import CallPlugin, GetSpec, MessageEntry, Output, Usage
from aid.spec import AgentSpecAdapter, ClaudeSdkSpec, NativeSpec
from plugins.forks import BTW_NATIVE_TOOLS, CLAUDE_SESSION_FILE, HISTORY_FILE, PREAMBLE, btw_tools, is_fork
from tests.conftest import acp_spec, py_spec
from tests.test_claude_sdk import FAKE_CLAUDE, FAKE_ID

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from pydantic import JsonValue

    from aid.launcher import ForkserverLauncher
    from aid.paths import Paths


TIMEOUT = int(os.environ.get("AID_TEST_TIMEOUT", "30"))
PLUGINS = Path(__file__).parent.parent / "plugins"


@asynccontextmanager
async def serving(paths: Paths, launcher: ForkserverLauncher, plugin_dirs: list[Path]) -> AsyncGenerator[Paths]:
    """A daemon on `paths`; with the bundled plugins, forks serving before it yields."""
    async with anyio.create_task_group() as tg:
        await tg.start(Daemon(paths, launcher, plugin_dirs=plugin_dirs).serve)
        if plugin_dirs:
            async with aid.connect(paths) as client:
                with anyio.fail_after(TIMEOUT):
                    while True:
                        try:
                            await client.call_plugin("forks", "probe")
                        except aid.AidError as error:
                            if error.code != "no_plugin":
                                break
                        await anyio.sleep(0.05)
        yield paths
        tg.cancel_scope.cancel()


@pytest.fixture
async def daemon(paths: Paths, launcher: ForkserverLauncher, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Paths]:
    monkeypatch.setenv(ENV_STATE_DIR, str(paths.state_dir))
    async with serving(paths, launcher, [PLUGINS]) as served:
        yield served


def forks_only(tmp_path: Path) -> str:
    """A plugins path holding only the forks plugin, for the workers: its `fork` tool."""
    path = tmp_path / "plugins"
    path.mkdir()
    (path / "forks").symlink_to(PLUGINS / "forks")
    return str(path)


def test_fork_names() -> None:
    assert is_fork("parent.fork-0a1b2c")
    assert not is_fork("parent")
    assert not is_fork("parent.fork-0a1b2c.x")


async def test_a_fork_answers_its_parent_and_is_deleted(daemon: Paths, tmp_path: Path) -> None:
    """The parent reads a file, then forks: the fork's answer is the parent's turn as the fork saw it, so it
    proves the fork started from the running turn, not from history.json."""
    (tmp_path / "notes.txt").write_text("the answer is 42\n")
    spec = py_spec(tmp_path, "agents:coder")
    spec = spec.model_copy(update={"env": {**spec.env, ENV_PLUGINS_PATH: forks_only(tmp_path)}})
    plan = json.dumps([["read", {"path": "notes.txt"}], ["fork", {"instructions": "What is the answer?"}]])
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            parent = await client.create("parent", spec)
            started = (await parent.run(plan)).output
            assert isinstance(started, str) and "Fork parent.fork-" in started
            while True:
                entries = (await parent.history(limit=1000)).entries
                messages = [e for e in entries if isinstance(e.item, MessageEntry)]
                names = {info.name for info in await client.sessions()}
                status = await parent.status()
                # The fork's answer either reaches the parent's running turn before its next request, or wakes a
                # turn of its own once that turn ends: done when it is recorded and the parent is idle.
                if messages and not status.busy and status.pending == 0 and names == {"parent"}:
                    summary = await parent.summary()
                    break
                await anyio.sleep(0.05)
    [message] = [e.item for e in messages if isinstance(e.item, MessageEntry)]
    assert message.sender is not None and is_fork(message.sender)
    # The fork's turn is recorded in the parent after its answer, and the parent's totals count it. Not always next
    # to it: an answer that lands mid-turn can have the parent's own entries recorded in between.
    [after] = [e.item for e in entries if e.seq > messages[0].seq and isinstance(e.item, Usage) and e.item.agent]
    assert after.agent == f"fork {message.sender}"
    assert after.requests == 1 and after.context_used is None
    # The parent's turn, the fork's, and the parent's wake when the answer came after the turn's last request.
    woken = sum(isinstance(e.item, Output) for e in entries) == 2
    assert summary.requests == 3 + 1 + (1 if woken else 0)
    assert "the answer is 42" in message.text
    assert PREAMBLE in message.text


async def test_only_a_native_session_without_a_parent_may_fork(daemon: Paths, tmp_path: Path) -> None:
    async with aid.connect(daemon) as client:
        await client.create("plain", py_spec(tmp_path, "agents:steady"))
        child = py_spec(tmp_path, "agents:steady").model_copy(update={"parent": "plain"})
        await client.create("child", child)

        async def fork(caller: str | None) -> None:
            args: dict[str, JsonValue] = {"snapshot": str(tmp_path / "seed.json"), "instructions": "look"}
            await client.call(CallPlugin(plugin="forks", method="fork", args=args, caller=caller))

        with pytest.raises(aid.AidError, match="only a session"):
            await fork(None)
        with pytest.raises(aid.AidError, match="cannot fork"):
            await fork("child")
        assert {info.name for info in await client.sessions()} == {"plain", "child"}


async def person_fork(client: aid.Client, session: str, mode: str, caller: str | None = None) -> str:
    args: dict[str, JsonValue] = {"session": session, "mode": mode}
    name = await client.call(CallPlugin(plugin="forks", method="person_fork", args=args, caller=caller))
    assert isinstance(name, str)
    return name


async def test_a_persons_fork_starts_from_the_parents_conversation(daemon: Paths, tmp_path: Path) -> None:
    """echo counts the prompts it sees: the fork's first answer counts the parent's too. The fork outlives the
    plugin's restart cleanup, which deletes only an agent's `.fork-` sessions."""
    async with aid.connect(daemon) as client:
        parent = await client.create("parent", py_spec(tmp_path, "agents:echo"))
        await parent.run("one")
        name = await person_fork(client, "parent", "fork")
        answer = (await client.session(name).run("two")).output
        infos = {info.name: info for info in await client.sessions()}
    assert name.startswith("parent.branch-") and not is_fork(name)
    assert answer == "turn 2: echo two"
    assert infos[name].parent == "parent"


async def test_a_btw_reads_only_what_its_parent_could(daemon: Paths, tmp_path: Path) -> None:
    async with aid.connect(daemon) as client:
        await client.create("coder", py_spec(tmp_path, "agents:coder"))
        name = await person_fork(client, "coder", "btw")
        spec = AgentSpecAdapter.validate_python(await client.call(GetSpec(session=name)))
        narrow = py_spec(tmp_path, "agents:coder").model_copy(update={"tools": ["read", "s.*"]})
        await client.create("narrow", narrow)
        narrowed = AgentSpecAdapter.validate_python(
            await client.call(GetSpec(session=await person_fork(client, "narrow", "btw")))
        )
    assert name.startswith("coder.btw-")
    assert isinstance(spec, NativeSpec) and spec.tools == list(BTW_NATIVE_TOOLS)
    assert isinstance(narrowed, NativeSpec) and narrowed.tools == ["read", "search", "skill"]


async def test_only_a_person_forks_a_session_this_way(daemon: Paths, tmp_path: Path) -> None:
    async with aid.connect(daemon) as client:
        await client.create("parent", py_spec(tmp_path, "agents:echo"))
        with pytest.raises(aid.AidError, match="only a person"):
            await person_fork(client, "parent", "fork", caller="parent")
        with pytest.raises(aid.AidError) as unsupported:
            await client.create("acp", acp_spec(tmp_path))
            await person_fork(client, "acp", "fork")
        assert {info.name for info in await client.sessions()} == {"parent", "acp"}
    assert unsupported.value.code == "unsupported"


async def test_a_claude_sdk_session_forks_its_claude_conversation(daemon: Paths, tmp_path: Path) -> None:
    """No snapshot from Claude Code's MCP server: the fork resumes a copy of the parent's Claude session, told by
    the preamble what it is, and its answer comes back to the parent as a message."""
    fake = tmp_path / "claude"
    fake.write_text(FAKE_CLAUDE)
    fake.chmod(0o755)
    argv_log, stdin_log = tmp_path / "argv.log", tmp_path / "stdin.log"
    env = {"FAKE_CLAUDE_ARGV": str(argv_log), "FAKE_CLAUDE_STDIN": str(stdin_log)}
    spec = ClaudeSdkSpec(cwd=str(tmp_path), model="haiku", command=[str(fake)], env=env, aid_tools=False)
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            parent = await client.create("sdk", spec)
            await parent.run("hello")
            args: dict[str, JsonValue] = {"instructions": "check the claim"}
            name = await client.call(CallPlugin(plugin="forks", method="fork", args=args, caller="sdk"))
            entries = (await parent.history(limit=1000)).entries
            while not any(isinstance(e.item, MessageEntry) for e in entries):
                entries += (await parent.history(after=entries[-1].seq, wait=5)).entries
    [message] = [e.item for e in entries if isinstance(e.item, MessageEntry)]
    assert isinstance(name, str) and is_fork(name) and message.sender == name
    assert f"--resume {FAKE_ID} --fork-session" in argv_log.read_text().splitlines()[-1]
    assert PREAMBLE in stdin_log.read_text()


def test_btw_ceiling_follows_the_parents() -> None:
    assert btw_tools(None) == list(BTW_NATIVE_TOOLS)
    assert btw_tools(["read", "shell"]) == ["read"]


def test_the_files_read_are_the_engines() -> None:
    assert HISTORY_FILE == native.HISTORY_FILE
    assert CLAUDE_SESSION_FILE == claude_sdk.SESSION_ID_FILE


async def test_a_restart_delivers_a_finished_forks_answer_and_reports_a_lost_one(
    paths: Paths, launcher: ForkserverLauncher, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Forks the plugin's last run left behind: one whose turn ended still answers, with its usage; one that
    never ended is reported lost. Both are deleted."""
    monkeypatch.setenv(ENV_STATE_DIR, str(paths.state_dir))
    child = py_spec(tmp_path, "agents:echo").model_copy(update={"parent": "parent"})
    with anyio.fail_after(TIMEOUT):
        async with serving(paths, launcher, []), aid.connect(paths) as client:
            await client.create("parent", py_spec(tmp_path, "agents:echo"))
            finished = await client.create("parent.fork-aaaaaa", child)
            await client.create("parent.fork-bbbbbb", child)
            await finished.run("look it up")
        async with serving(paths, launcher, [PLUGINS]), aid.connect(paths) as client:
            parent = client.session("parent")
            while True:
                entries = (await parent.history(limit=1000)).entries
                names = {info.name for info in await client.sessions()}
                if sum(isinstance(e.item, MessageEntry) for e in entries) == 2 and names == {"parent"}:
                    break
                await anyio.sleep(0.05)
    messages = {e.item.sender: e.item.text for e in entries if isinstance(e.item, MessageEntry)}
    assert messages["parent.fork-aaaaaa"] == "turn 1: echo look it up"
    assert messages["parent.fork-bbbbbb"].startswith("Fork parent.fork-bbbbbb was lost")
    [usage] = [e.item for e in entries if isinstance(e.item, Usage) and e.item.agent is not None]
    assert usage.agent == "fork parent.fork-aaaaaa"
