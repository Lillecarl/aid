"""SetModel (#85): a session's model changes after creation; native restarts on it, ACP refuses it."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import anyio
import pytest

import aid
from aid.protocol import AidError, Lifecycle, Started
from aid.spec import ClaudeSdkSpec, NativeSpec
from tests.conftest import acp_spec, py_spec
from tests.test_claude_sdk import FAKE_CLAUDE
from tests.test_tool_permissions import SCRIPTED_PROVIDER

if TYPE_CHECKING:
    from pathlib import Path

    from aid.paths import Paths

TIMEOUT = 30


async def test_a_native_session_restarts_on_its_new_model(daemon: Paths, tmp_path: Path) -> None:
    plugins = tmp_path / "plugins"
    (plugins / "scripted").mkdir(parents=True)
    (plugins / "scripted" / "__init__.py").write_text(SCRIPTED_PROVIDER)
    spec = py_spec(tmp_path, "agents:coder", aid.PermissionMode.ALLOW, AID_PLUGINS_PATH=str(plugins))
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("switch", spec)
            await session.start()
            first = (await session.status()).pid
            await session.set_model("scripted/planned")
            after = (await session.status()).pid
            entries = [e.item for e in (await session.history(limit=1000)).entries]
    assert after is not None and after != first
    saved = NativeSpec.model_validate(json.loads((daemon.session_dir("switch") / "spec.json").read_text()))
    assert saved.model == "scripted/planned"
    assert [(e.event, e.detail) for e in entries if isinstance(e, Lifecycle)] == [("model", "scripted/planned")]
    assert [e.model for e in entries if isinstance(e, Started)][-1] == "scripted/planned"


async def test_a_claude_sdk_session_takes_its_new_model_live(daemon: Paths, tmp_path: Path) -> None:
    fake = tmp_path / "claude"
    fake.write_text(FAKE_CLAUDE)
    fake.chmod(0o755)
    stdin_log = tmp_path / "stdin.log"
    env = {"FAKE_CLAUDE_ARGV": str(tmp_path / "argv.log"), "FAKE_CLAUDE_STDIN": str(stdin_log)}
    spec = ClaudeSdkSpec(
        cwd=str(tmp_path), model="opus", command=[str(fake)], env={**env, "FAKE_CLAUDE_MODE": "persist"}
    )
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("sdk", spec)
            await session.run("one")
            first = (await session.status()).pid
            await session.set_model("haiku")
            await session.run("two")
            after = (await session.status()).pid
    assert first is not None and after == first
    sent = [json.loads(line) for line in stdin_log.read_text().splitlines() if '"set_model"' in line]
    assert [line["request"]["model"] for line in sent] == ["haiku"]
    saved = ClaudeSdkSpec.model_validate(json.loads((daemon.session_dir("sdk") / "spec.json").read_text()))
    assert saved.model == "haiku"


async def test_plan_mode_is_a_claude_sdk_setting(daemon: Paths, tmp_path: Path) -> None:
    """#87: saved in the spec, shown in the status, marked in the history; only Claude Code plans."""
    spec = ClaudeSdkSpec(cwd=str(tmp_path), model="opus", command=["claude"])
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("sdk", spec)
            await session.set_plan(True)
            on = (await session.status()).plan
            await session.set_plan(False)
            entries = [e.item for e in (await session.history(limit=1000)).entries]
            native = await client.create("native", py_spec(tmp_path, "agents:echo"))
            with pytest.raises(AidError) as refused:
                await native.set_plan(True)
            native_status = await native.status()
    assert on is True
    saved = ClaudeSdkSpec.model_validate(json.loads((daemon.session_dir("sdk") / "spec.json").read_text()))
    assert saved.plan is False
    assert [(e.event, e.detail) for e in entries if isinstance(e, Lifecycle)] == [
        ("planning", "on"),
        ("planning", "off"),
    ]
    assert refused.value.code == "unsupported"
    assert native_status.plan is None


async def test_an_acp_session_keeps_its_agents_model(daemon: Paths, tmp_path: Path) -> None:
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as client:
            session = await client.create("acp", acp_spec(tmp_path))
            with pytest.raises(AidError) as refused:
                await session.set_model("anything/else")
    assert refused.value.code == "unsupported"
