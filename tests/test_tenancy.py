from __future__ import annotations

import json
import typing
from pathlib import Path
from typing import TYPE_CHECKING

import anyio
import pytest

import aid
from aid import tenancy
from aid.daemon import Daemon
from aid.plugins import Grant
from aid.protocol import (
    Access,
    AidError,
    CallPlugin,
    Cost,
    CreateSession,
    GetHistory,
    GetStatus,
    Principal,
    Request,
    SendMessage,
    SessionInfo,
    SessionInfosAdapter,
    SetSupervisor,
    Usage,
)
from aid.spec import AgentKind, McpHttp, McpStdio, NativeSpec, Sandbox
from aid.web.zws import Visible
from tests.conftest import py_spec
from tests.test_agent_control import RecordingLauncher, agent_client

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from aid.launcher import ForkserverLauncher
    from aid.paths import Paths

TIMEOUT = 30
ALICE = Principal(user="alice@example.com")
BOB = Principal(user="bob@example.com", groups=["engineering"])
ADMIN = Principal(user="root@example.com", groups=["ops"])
CAROL = Principal(user="carol@example.com")
NOBODY = Principal(user="nobody@example.com")
DAVE = Principal(user="dave@example.com")
EVERY = sorted([Grant.READ, Grant.PROMPT, Grant.MESSAGE, Grant.PERMISSIONS, Grant.MANAGE])
POLICY = tenancy.Policy.model_validate(
    {
        "roles": {
            "member": {"grants": ["read", "prompt", "message", "permissions", "manage"]},
            "admin": {
                "grants": ["read", "prompt", "message", "permissions", "manage"],
                "others": ["read", "prompt", "message", "permissions", "manage"],
            },
            "metered": {
                "grants": ["read", "prompt", "message", "permissions", "manage"],
                "limits": {"monthly_budget": 0.01},
            },
            "developer": {
                "grants": ["read", "prompt", "message", "permissions", "manage"],
                "limits": {"confined": True, "roots": ["/srv/aid/{user}"], "models": ["test/.*"], "max_sessions": 2},
            },
        },
        "bindings": [
            {"role": "member", "users": ["Alice@Example.com"], "groups": ["engineering"]},
            {"role": "admin", "groups": ["ops"]},
            {"role": "developer", "users": ["carol@example.com"]},
            {"role": "metered", "users": ["dave@example.com"]},
        ],
    }
)


def _request_classes() -> list[type[Request]]:
    union = typing.get_args(Request.__value__)[0]
    return list(typing.get_args(union))


def test_every_op_is_classified_and_names_its_session() -> None:
    ops = {cls.model_fields["op"].default: cls for cls in _request_classes()}
    assert set(ops) == set(tenancy.OPS)
    for op, scope in tenancy.OPS.items():
        if scope is tenancy.OpScope.SESSION and op not in ("send", "call_plugin"):
            assert "session" in ops[op].model_fields, op
    for op in tenancy.PERSON_NEEDS:
        assert op in tenancy.OPS, op


def test_roles_bind_by_user_without_case_and_by_group() -> None:
    assert tenancy.roles_of(POLICY, ALICE) == ["member"]
    assert tenancy.roles_of(POLICY, BOB) == ["member"]
    assert tenancy.roles_of(POLICY, NOBODY) == []
    alice = tenancy.access(POLICY, ALICE)
    assert (alice.unrestricted, alice.own, alice.others) == (False, EVERY, [])
    assert tenancy.access(POLICY, ADMIN).others == EVERY
    assert tenancy.access(POLICY, CAROL).roots == ["/srv/aid/carol@example.com"]
    assert tenancy.access(None, ALICE).unrestricted
    assert tenancy.access(POLICY, None).unrestricted


def test_a_refusal_hides_what_the_person_cannot_read() -> None:
    owners: dict[str, str | None] = {"a": ALICE.user, "b": BOB.user, "op": None}
    alice = tenancy.access(POLICY, ALICE)
    assert tenancy.refusal(alice, GetStatus(session="a"), owners) is None
    assert tenancy.refusal(alice, GetStatus(session="b"), owners) == ("not_found", "no session named 'b'")
    assert tenancy.refusal(alice, GetStatus(session="op"), owners) == ("not_found", "no session named 'op'")
    assert tenancy.refusal(alice, SendMessage(to="b", text="hi"), owners) == ("not_found", "no session named 'b'")
    person_fork = CallPlugin(plugin="forks", method="person_fork", args={"session": "a"})
    assert tenancy.refusal(alice, person_fork, owners) is None
    other = CallPlugin(plugin="campaign", method="start", args={})
    assert tenancy.refusal(alice, other, owners) == ("forbidden", "plugin call campaign.start is the operator's")
    watcher = Access(user="w@example.com", unrestricted=False, own=EVERY, others=[Grant.READ])
    child = CreateSession(name="c", spec=py_spec(Path("/"), "agents:echo").model_copy(update={"parent": "a"}))
    assert tenancy.refusal(watcher, child, owners) == ("forbidden", "no role of 'w@example.com' grants manage on 'a'")
    watched = SetSupervisor(session="w", supervisor="a")
    refused_link = tenancy.refusal(watcher, watched, {**owners, "w": "w@example.com"})
    assert refused_link == ("forbidden", "no role of 'w@example.com' grants message on 'a'")
    reader = Access(user="r@example.com", unrestricted=False, own=[Grant.READ])
    refused = tenancy.refusal(reader, GetStatus(session="x"), {"x": "r@example.com"})
    assert refused is None
    assert tenancy.refusal(reader, SendMessage(to="x", text="hi"), {"x": "r@example.com"}) == (
        "forbidden",
        "no role of 'r@example.com' grants message on 'x'",
    )


def _confined(**fields: object) -> NativeSpec:
    base = {
        "cwd": "/srv/aid/carol@example.com/repo",
        "agent": "coder",
        "model": "test/model",
        "sandbox": Sandbox().model_dump(),
    }
    return NativeSpec.model_validate({**base, **fields})


def test_a_confined_role_permits_only_a_sandboxed_spec_inside_its_roots() -> None:
    assert tenancy.permits(POLICY, CAROL, _confined(), held=0, whole=True) is None
    assert tenancy.permits(POLICY, CAROL, _confined(tools=["read"], tags={"k": "v"}), held=0, whole=True) is None
    cases = {
        "sandboxed": _confined(sandbox=None),
        "outside": _confined(cwd="/srv/aid/bob@example.com"),
        "writable '/etc'": _confined(sandbox={"writable": ["/etc"]}),
        "env is not allowed": _confined(env={"LD_PRELOAD": "/tmp/x.so"}),
        "python_path is not allowed": _confined(python_path=["/tmp"]),
        "target is not allowed": _confined(agent=None, target="os:system"),
        "model_settings is not allowed": _confined(model_settings={"api_base": "https://evil.example"}),
        "model 'other/model'": _confined(model="other/model"),
        "must name its model": _confined(model=None),
        "is not stdio": _confined(mcp_servers=[McpHttp(name="web", url="http://10.0.0.1/").model_dump()]),
    }
    for expected, spec in cases.items():
        why = tenancy.permits(POLICY, CAROL, spec, held=0, whole=True)
        assert why is not None and expected in why, (expected, why)
    stdio = _confined(mcp_servers=[McpStdio(name="fs", command=["mcp-fs"]).model_dump()])
    assert tenancy.permits(POLICY, CAROL, stdio, held=0, whole=True) is None
    # A plugin's child copies its parent: seed_history passes, the sandbox and roots still hold.
    assert tenancy.permits(POLICY, CAROL, _confined(seed_history="/state/fork.json"), held=0, whole=False) is None
    assert tenancy.permits(POLICY, CAROL, _confined(sandbox=None), held=0, whole=False) is not None
    full = tenancy.permits(POLICY, CAROL, _confined(), held=2, whole=True)
    assert full is not None and "holds 2 sessions" in full
    assert (
        tenancy.permits(POLICY, NOBODY, _confined(), held=0, whole=True)
        == "no role of 'nobody@example.com' grants manage"
    )


def test_paths_compare_after_normalising() -> None:
    assert tenancy.permits(POLICY, CAROL, _confined(cwd="/srv/aid/carol@example.com/../bob"), held=0, whole=True)
    assert tenancy.permits(POLICY, CAROL, _confined(cwd="/srv/aid/carol@example.com.evil"), held=0, whole=True)
    assert tenancy.permits(POLICY, CAROL, _confined(cwd="/srv/aid/carol@example.com"), held=0, whole=True) is None


def _info(name: str, owner: str | None, *, private: bool = False) -> SessionInfo:
    return SessionInfo(name=name, kind=AgentKind.NATIVE, running=False, owner=owner, private=private)


def test_the_events_relay_passes_on_only_what_the_person_reads() -> None:
    visible = Visible(tenancy.access(POLICY, ALICE), {"a"})
    visible.prefixes[b"session/"] += 1
    assert visible.forward([b"session/a/status/", b"{}"]) == [b"session/a/status/", b"{}"]
    assert visible.forward([b"session/b/status/", b"{}"]) is None
    assert visible.forward([b"sessions/", SessionInfosAdapter.dump_json([_info("a", ALICE.user)])]) is None
    visible.prefixes[b"sessions/"] += 1
    listed = SessionInfosAdapter.dump_json(
        [_info("a", ALICE.user), _info("b", BOB.user), _info("n", ALICE.user), _info("p", ALICE.user, private=True)]
    )
    forwarded = visible.forward([b"sessions/", listed])
    assert forwarded is not None
    assert [i.name for i in SessionInfosAdapter.validate_json(forwarded[1])] == ["a", "n"]
    assert visible.forward([b"session/n/history/", b"{}"]) is not None
    visible.prefixes[b"session/"] -= 1
    assert visible.forward([b"session/n/history/", b"{}"]) is None


@pytest.fixture
async def tenants(paths: Paths, launcher: ForkserverLauncher) -> AsyncIterator[tuple[Paths, RecordingLauncher]]:
    recorder = RecordingLauncher(launcher)
    async with anyio.create_task_group() as tg:
        await tg.start(Daemon(paths, recorder, plugin_dirs=[], policy=POLICY).serve)
        yield paths, recorder
        tg.cancel_scope.cancel()


async def test_people_see_and_drive_only_their_own_sessions(
    tenants: tuple[Paths, RecordingLauncher], tmp_path: Path
) -> None:
    paths, launcher = tenants
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(paths) as control:
            alice, bob = control.acting_for(ALICE), control.acting_for(BOB)
            claimed = py_spec(tmp_path, "agents:control_probe").model_copy(update={"owner": BOB.user})
            await alice.create("a1", claimed)
            a1_worker = launcher.launches[-1]
            await bob.create("b1", py_spec(tmp_path, "agents:echo"))
            await control.create("ops", py_spec(tmp_path, "agents:echo"))
            await control.create("a1.child", py_spec(tmp_path, "agents:echo").model_copy(update={"parent": "a1"}))

            assert {i.name: i.owner for i in await control.sessions()} == {
                "a1": ALICE.user,
                "a1.child": ALICE.user,
                "b1": BOB.user,
                "ops": None,
            }
            assert sorted(i.name for i in await alice.sessions()) == ["a1", "a1.child"]
            assert [i.name for i in (await bob.find_sessions()).sessions] == ["b1"]
            admin = control.acting_for(ADMIN)
            assert sorted(i.name for i in await admin.sessions()) == ["a1", "a1.child", "b1", "ops"]
            assert (await alice.session("a1").status()).owner == ALICE.user

            for call in (
                bob.session("a1").status(),
                bob.call(GetHistory(session="a1")),
                bob.session("a1").stop(),
                bob.send_message("a1", "hi"),
                bob.session("ops").status(),
                bob.create("b2", py_spec(tmp_path, "agents:echo").model_copy(update={"supervisor": "a1"})),
            ):
                with pytest.raises(AidError) as hidden:
                    await call
                assert hidden.value.code == "not_found", hidden.value
            await admin.session("b1").stop()

            for call in (bob.plugins(), bob.call_plugin("campaign", "status")):
                with pytest.raises(AidError, match="the operator's"):
                    await call
            with pytest.raises(AidError, match="grants read"):
                await control.acting_for(NOBODY).sessions()
            assert (await bob.access()).roles == ["member"]
            assert (await control.access()).unrestricted

            async with agent_client(a1_worker) as agent:
                assert sorted(i.name for i in await agent.sessions()) == ["a1", "a1.child"]
                with pytest.raises(AidError, match="no session named 'b1'"):
                    await agent.call(GetHistory(session="b1"))
                with pytest.raises(AidError, match="no session named 'ops'"):
                    await agent.send_message("ops", "leak")
                await agent.send_message("a1.child", "fine")


async def test_the_operator_gives_a_session_and_its_children_to_a_person(
    tenants: tuple[Paths, RecordingLauncher], tmp_path: Path
) -> None:
    paths, _ = tenants
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(paths) as control:
            alice = control.acting_for(ALICE)
            await control.create("old", py_spec(tmp_path, "agents:echo"))
            await control.create("old.child", py_spec(tmp_path, "agents:echo").model_copy(update={"parent": "old"}))
            assert await alice.sessions() == []
            with pytest.raises(AidError, match="the operator's"):
                await alice.session("old").set_owner(ALICE.user)
            await control.session("old").set_owner(ALICE.user)
            assert sorted(i.name for i in await alice.sessions()) == ["old", "old.child"]
            await control.session("old").set_owner(None)
            assert await alice.sessions() == []
        saved = NativeSpec.model_validate_json((paths.session_dir("old.child") / "spec.json").read_bytes())
        assert saved.owner is None


def test_the_most_generous_role_sets_the_budget() -> None:
    assert tenancy.budget([]) == 0.0
    assert tenancy.budget([tenancy.Limits(monthly_budget=1), tenancy.Limits(monthly_budget=5)]) == 5
    assert tenancy.budget([tenancy.Limits(monthly_budget=1), None]) is None
    assert tenancy.budget([tenancy.Limits(monthly_budget=1), tenancy.Limits()]) is None


async def test_a_spent_budget_refuses_new_turns(tenants: tuple[Paths, RecordingLauncher], tmp_path: Path) -> None:
    paths, _ = tenants
    priced = Usage(cost=Cost(amount=0.02, currency="USD"))
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(paths) as control:
            dave = control.acting_for(DAVE)
            await dave.create("d1", py_spec(tmp_path, "agents:echo"))
            await dave.create("d2", py_spec(tmp_path, "agents:echo"))
            await control.create("ops", py_spec(tmp_path, "agents:echo"))
            await dave.session("d1").run("hi")
            # A fork's relayed turn counts in the fork's own session, not again in its parent.
            await control.send_message("d2", "a fork's answer", usage=priced.model_copy(update={"agent": "fork d2.f"}))
            assert (await dave.access()).spent == 0
            await control.send_message("d2", "spent", usage=priced)
            held = await dave.access()
            assert (held.budget, held.spent) == (0.01, 0.02)
            with pytest.raises(AidError, match=r"spent \$0.02 of the \$0.01 monthly budget") as refused:
                await dave.session("d1").run("again")
            assert refused.value.code == "budget_spent"
            await control.send_message("ops", "the operator's", usage=priced)
            assert (await dave.access()).spent == 0.02
        assert json.loads((paths.state_dir / "spend.json").read_text()).keys() == {DAVE.user}


async def test_a_confined_person_cannot_create_what_runs_outside_the_sandbox(
    tenants: tuple[Paths, RecordingLauncher], tmp_path: Path
) -> None:
    paths, _ = tenants
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(paths) as control:
            carol = control.acting_for(CAROL)
            with pytest.raises(AidError, match="target is not allowed") as refused:
                await carol.create("c1", py_spec(tmp_path, "agents:echo"))
            assert refused.value.code == "forbidden"
            assert await control.sessions() == []


async def test_without_a_policy_a_person_is_the_operator(daemon: Paths, tmp_path: Path) -> None:
    with anyio.fail_after(TIMEOUT):
        async with aid.connect(daemon) as control:
            await control.create("ops", py_spec(tmp_path, "agents:echo"))
            alice = control.acting_for(ALICE)
            await alice.create("a1", py_spec(tmp_path, "agents:echo"))
            assert sorted(i.name for i in await alice.sessions()) == ["a1", "ops"]
            assert (await alice.session("ops").status()).owner is None
            assert (await alice.session("a1").status()).owner == ALICE.user
            assert (await alice.access()).unrestricted
