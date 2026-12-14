"""Rewind (#86): a claude-sdk session goes back to the end of an earlier turn; the history keeps the rest, marked."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anyio
import pytest

import aid
from aid.protocol import AidError, Lifecycle, Output
from aid.spec import ClaudeSdkSpec
from tests.conftest import py_spec
from tests.test_claude_sdk import FAKE_CLAUDE

if TYPE_CHECKING:
    from pathlib import Path

    from aid.paths import Paths

TIMEOUT = 30


async def test_a_claude_sdk_session_goes_back_to_an_earlier_turn(daemon: Paths, tmp_path: Path) -> None:
    fake = tmp_path / "claude"
    fake.write_text(FAKE_CLAUDE)
    fake.chmod(0o755)
    argv_log = tmp_path / "argv.log"
    env = {"FAKE_CLAUDE_ARGV": str(argv_log), "FAKE_CLAUDE_STDIN": str(tmp_path / "stdin.log")}
    spec = ClaudeSdkSpec(
        cwd=str(tmp_path), model="opus", command=[str(fake)], env={**env, "FAKE_CLAUDE_MODE": "persist"}
    )
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("sdk", spec)
            await session.run("one")
            await session.run("two")
            entries = (await session.history(limit=1000)).entries
            [first, second] = [e for e in entries if isinstance(e.item, Output)]
            await session.rewind(first.turn)
            again = await session.run("again")
            with pytest.raises(AidError) as missing:
                await session.rewind("no-such-turn")
            marks = [e.item for e in (await session.history(limit=1000)).entries if isinstance(e.item, Lifecycle)]
    assert isinstance(first.item, Output) and first.item.anchor == "a-1"
    assert isinstance(second.item, Output) and second.item.anchor == "a-2"
    assert [(m.event, m.detail) for m in marks] == [("rewound", first.turn)]
    assert again.output == "turn 1"  # the resumed process's first turn
    assert "--resume-session-at a-1" in argv_log.read_text().splitlines()[-1]
    assert missing.value.code == "not_found"


async def test_a_turn_without_an_anchor_cannot_be_gone_back_to(daemon: Paths, tmp_path: Path) -> None:
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("native", py_spec(tmp_path, "agents:echo"))
            await session.run("hello")
            [done] = [e for e in (await session.history(limit=1000)).entries if isinstance(e.item, Output)]
            with pytest.raises(AidError) as refused:
                await session.rewind(done.turn)
    assert refused.value.code == "unsupported"
