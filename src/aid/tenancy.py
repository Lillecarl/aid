"""Tenants on one daemon (aid#90, docs/multitenancy.md): what a principal's roles grant, which ops name whose
session, and whether a spec stays inside a role's limits. Pure: the daemon and aid web own every effect."""

from __future__ import annotations

import posixpath
import re
import tomllib
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Final

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from aid.plugins import NEEDS, Grant
from aid.protocol import Access, CallPlugin, CreateSession, Principal, SendMessage, SetSupervisor
from aid.spec import AgentKind, ClaudeSdkSpec, McpStdio, NativeSpec

if TYPE_CHECKING:
    from pathlib import Path

    from aid.protocol import Request
    from aid.spec import AgentSpec

USER: Final = "{user}"
"""In a role's `roots`: the owner's user name."""


class OpScope(StrEnum):
    SESSION = "session"
    """Names a session: checked against its owner."""
    GLOBAL = "global"
    """Names none: needs only the grant."""
    OPERATOR = "operator"
    """Never from a principal: the plugin registry, model slots, supervision internals, a running turn's own."""


OPS: Final[dict[str, OpScope]] = {
    "status": OpScope.SESSION,
    "create": OpScope.GLOBAL,
    "list": OpScope.GLOBAL,
    "prompt": OpScope.SESSION,
    "cancel": OpScope.SESSION,
    "steer": OpScope.OPERATOR,
    "compact": OpScope.SESSION,
    "start": OpScope.SESSION,
    "stop": OpScope.SESSION,
    "delete": OpScope.SESSION,
    "cd": OpScope.SESSION,
    "sandbox": OpScope.SESSION,
    "supervisor": OpScope.SESSION,
    "tags": OpScope.SESSION,
    "owner": OpScope.OPERATOR,
    "hide": OpScope.SESSION,
    "find_sessions": OpScope.GLOBAL,
    "work_open": OpScope.OPERATOR,
    "work_output": OpScope.OPERATOR,
    "work_close": OpScope.OPERATOR,
    "note": OpScope.OPERATOR,
    "cd_request": OpScope.OPERATOR,
    "cd_answer": OpScope.SESSION,
    "agents": OpScope.GLOBAL,
    "models": OpScope.GLOBAL,
    "history": OpScope.SESSION,
    "summary": OpScope.SESSION,
    "live": OpScope.SESSION,
    "send": OpScope.SESSION,
    "withdraw": OpScope.SESSION,
    "receive": OpScope.OPERATOR,
    "answer_permission": OpScope.SESSION,
    "set_permissions": OpScope.SESSION,
    "set_model": OpScope.SESSION,
    "plan": OpScope.SESSION,
    "rewind": OpScope.SESSION,
    "mcp_status": OpScope.SESSION,
    "mcp_reconnect": OpScope.SESSION,
    "add_plugin": OpScope.OPERATOR,
    "plugins": OpScope.OPERATOR,
    "remove_plugin": OpScope.OPERATOR,
    "call_plugin": OpScope.SESSION,
    "serve_calls": OpScope.OPERATOR,
    "call_result": OpScope.OPERATOR,
    "spec": OpScope.OPERATOR,
    "attention": OpScope.OPERATOR,
    "publish_supervision": OpScope.OPERATOR,
    "model_slots": OpScope.OPERATOR,
    "model_slot": OpScope.OPERATOR,
    "model_slot_release": OpScope.OPERATOR,
    "access": OpScope.GLOBAL,
}
"""Every request op, as a principal may send it. `tests/test_tenancy.py` fails on an op missing here."""

PERSON_NEEDS: Final[dict[str, Grant]] = {**NEEDS, "withdraw": Grant.MESSAGE, "call_plugin": Grant.MANAGE}
"""The grant a principal's op needs: the plugins' table, plus what only people send. `access` needs none."""

PERSON_CALLS: Final = frozenset({("forks", "person_fork")})
"""The plugin methods a principal reaches (`PersonFork`); each names its session as the `session` argument."""

CONFINED_FIELDS: Final = frozenset(
    {
        "kind",
        "cwd",
        "aid_tools",
        "supervisor",
        "supervisor_permission_timeout",
        "supervisor_permission_absent_timeout",
        "supervisor_nudge_budget",
        "hooks",
        "parent",
        "tags",
        "owner",
        "agent",
        "instructions",
        "model",
        "permission",
        "tool_permissions",
        "mcp_servers",
        "permission_timeout",
        "ask_autoselect_after",
        "sandbox",
        "max_context",
        "max_requests",
        "instruction_providers",
        "skip_instructions",
        "tools",
        "spawn_models",
        "fresh_turns",
    }
)
"""The `NativeSpec` fields a confined role's person may set. Every other field must keep its default: each one left
out runs code or reads files outside the sandbox (`env`, `python_path`, `target`, `worker_*`, `seed_history`,
`supervisor_classifier` as `module:attr`), or sends the daemon's key elsewhere (`model_settings`' `api_base`). An
allowlist, so a field added to the spec later stays refused until someone decides it is safe."""


def _patterns(patterns: list[str]) -> list[str]:
    for pattern in patterns:
        try:
            re.compile(pattern)
        except re.error as error:
            raise ValueError(f"{pattern!r}: {error}") from None
    return patterns


def _absolute(roots: list[str]) -> list[str]:
    for root in roots:
        if not root.startswith("/"):
            raise ValueError(f"root {root!r} is not absolute")
    return roots


class Limits(BaseModel):
    """What a role's sessions may run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engines: frozenset[AgentKind] | None = None
    """None: any."""
    models: Annotated[list[str], AfterValidator(_patterns)] | None = None
    """Regexes a native or claude-sdk `model` must fullmatch; None: any, unset included."""
    confined: bool = False
    """Native only, sandboxed, inside `roots`, and only `CONFINED_FIELDS` set."""
    roots: Annotated[list[str], AfterValidator(_absolute)] = Field(default_factory=list[str])
    """Where a confined session's `cwd` and writable paths must lie; `{user}` is the owner."""
    max_sessions: Annotated[int, Field(ge=0)] | None = None
    """Sessions the owner holds, children included."""
    monthly_budget: Annotated[float, Field(ge=0)] | None = None
    """USD the owner's sessions may spend each calendar month (UTC); at it, new turns are refused. None: no limit."""

    @model_validator(mode="after")
    def _confined_roots(self) -> Limits:
        if self.confined and not self.roots:
            raise ValueError("a confined role needs roots")
        return self


class Role(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    grants: frozenset[Grant] = frozenset()
    """Over the person's own sessions."""
    others: frozenset[Grant] = frozenset()
    """Over sessions they do not own, the operator's included."""
    limits: Limits | None = None
    """None: the role's sessions run anything, so it is as trusted as the operator (docs/multitenancy.md)."""


class Binding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: str
    users: list[str] = Field(default_factory=list[str])
    """Emails, compared without case."""
    groups: list[str] = Field(default_factory=list[str])


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    roles: dict[str, Role]
    bindings: list[Binding] = Field(default_factory=list[Binding])

    @model_validator(mode="after")
    def _known_roles(self) -> Policy:
        for binding in self.bindings:
            if binding.role not in self.roles:
                raise ValueError(f"a binding names no role {binding.role!r}")
        return self


def load_policy(path: Path) -> Policy:
    with path.open("rb") as file:
        return Policy.model_validate(tomllib.load(file))


def roles_of(policy: Policy, principal: Principal) -> list[str]:
    user = principal.user.lower()
    groups = set(principal.groups)
    found = [b.role for b in policy.bindings if user in (u.lower() for u in b.users) or groups.intersection(b.groups)]
    return list(dict.fromkeys(found))


def access(policy: Policy | None, principal: Principal | None) -> Access:
    """What `principal` may do under `policy`. No principal is the operator; no policy makes everyone one."""
    if principal is None or policy is None:
        return Access(user=None if principal is None else principal.user, unrestricted=True)
    names = roles_of(policy, principal)
    roles = [policy.roles[name] for name in names]
    roots = [
        root.replace(USER, principal.user)
        for role in roles
        if role.limits is not None and role.limits.confined
        for root in role.limits.roots
    ]
    return Access(
        user=principal.user,
        unrestricted=False,
        roles=names,
        own=sorted({g for role in roles for g in role.grants}),
        others=sorted({g for role in roles for g in role.others}),
        roots=list(dict.fromkeys(roots)),
        budget=budget([role.limits for role in roles]),
    )


def budget(limits: list[Limits | None]) -> float | None:
    """The most generous monthly budget of a person's roles: a role without one sets no limit. No role, no spend."""
    if not limits:
        return 0.0
    amounts = [limit.monthly_budget if limit is not None else None for limit in limits]
    return None if None in amounts else max(a for a in amounts if a is not None)


def over_budget(held: Access) -> str | None:
    """Why `held`'s sessions may start no turn, or None while the month's budget lasts."""
    if held.unrestricted or held.budget is None or held.spent < held.budget:
        return None
    return f"{held.user!r} has spent ${held.spent:.2f} of the ${held.budget:.2f} monthly budget"


def granted(held: Access, owner: str | None) -> frozenset[Grant]:
    """The grants `held` holds over a session `owner` owns."""
    if held.unrestricted:
        return frozenset(Grant)
    mine = owner is not None and held.user is not None and owner.lower() == held.user.lower()
    return frozenset(held.own if mine else held.others)


def sees(held: Access, owner: str | None) -> bool:
    return Grant.READ in granted(held, owner)


def target(request: Request) -> str | None:
    """The session a session-scoped request acts on."""
    match request:
        case SendMessage():
            return request.to
        case CallPlugin():
            named = request.args.get("session")
            return named if isinstance(named, str) else None
        case _:
            session = getattr(request, "session", None)  # Session-scoped ops name it `session` (OPS, tested).
            return session if isinstance(session, str) else None


def _links(request: Request) -> list[tuple[str, Grant]]:
    """The sessions `request` links to beside its target, and the grant each link needs over its owner: a parent
    takes the child as its owner's (`manage`), a supervisor gets messages from it (`message`)."""
    match request:
        case CreateSession():
            links = [(request.spec.parent, Grant.MANAGE), (request.spec.supervisor, Grant.MESSAGE)]
        case SetSupervisor():
            links = [(request.supervisor, Grant.MESSAGE)]
        case _:
            links = []
    return [(name, need) for name, need in links if name is not None]


def refusal(held: Access, request: Request, owner_of: dict[str, str | None]) -> tuple[str, str] | None:
    """Why a principal may not send `request`, as (code, message), or None. `owner_of` maps each existing session
    to its owner. A session they cannot read is `not_found`: a refusal would confirm the name."""
    if held.unrestricted:
        return None
    scope = OPS.get(request.op, OpScope.OPERATOR)
    if scope is OpScope.OPERATOR:
        return "forbidden", f"{request.op!r} is the operator's"
    if isinstance(request, CallPlugin) and (request.plugin, request.method) not in PERSON_CALLS:
        return "forbidden", f"plugin call {request.plugin}.{request.method} is the operator's"
    need = PERSON_NEEDS.get(request.op)
    for name, link_need in _links(request):
        # A link reaches into the linked session: a child counts against its owner, a supervisor hears this one.
        if name in owner_of and sees(held, owner_of[name]) and link_need not in granted(held, owner_of[name]):
            return "forbidden", f"no role of {held.user!r} grants {link_need.value} on {name!r}"
    if scope is OpScope.GLOBAL:
        if need is not None and need not in held.own:
            return "forbidden", f"no role of {held.user!r} grants {need.value}"
        return None
    name = target(request)
    if name is None or name not in owner_of or not sees(held, owner_of[name]):
        return "not_found", f"no session named {name!r}"
    if need is not None and need not in granted(held, owner_of[name]):
        return "forbidden", f"no role of {held.user!r} grants {need.value} on {name!r}"
    return None


def _inside(path: str, roots: list[str]) -> bool:
    normal = posixpath.normpath(path)
    return any(normal == root or normal.startswith(root.rstrip("/") + "/") for root in map(posixpath.normpath, roots))


def spec_problems(limits: Limits, spec: AgentSpec, owner: str, *, whole: bool) -> list[str]:
    """What in `spec` the limits refuse; empty when they permit it. Paths must be resolved already. `whole` checks
    every field (a person's own create); without it, only what a plugin's child or a later change can move:
    engine, model, sandbox and paths."""
    problems: list[str] = []
    if limits.engines is not None and spec.kind not in limits.engines:
        problems.append(f"engine {spec.kind.value} is not allowed")
    if limits.models is not None:
        model = spec.model if isinstance(spec, NativeSpec | ClaudeSdkSpec) else None
        if model is None or not any(re.fullmatch(p, model) for p in limits.models):
            problems.append(f"model {model!r} is not allowed" if model else "this role must name its model")
    if not limits.confined:
        return problems
    if not isinstance(spec, NativeSpec):
        return [*problems, "a confined role runs native sessions only"]
    roots = [root.replace(USER, owner) for root in limits.roots]
    if spec.sandbox is None:
        problems.append("a confined role's sessions run sandboxed")
    if not _inside(spec.cwd, roots):
        problems.append(f"cwd {spec.cwd!r} is outside {roots}")
    for path in spec.sandbox.writable if spec.sandbox is not None else []:
        if not _inside(path, roots):
            problems.append(f"writable {path!r} is outside {roots}")
    if whole:
        actual = spec.model_dump(mode="json")
        default = NativeSpec.model_construct(cwd=spec.cwd).model_dump(mode="json")  # Defaults, unvalidated.
        problems += [
            f"{key} is not allowed" for key in actual if key not in CONFINED_FIELDS and actual[key] != default[key]
        ]
        problems += [
            f"MCP server {server.name!r} is not stdio: it would run outside the sandbox"
            for server in spec.mcp_servers
            if not isinstance(server, McpStdio)
        ]
    return problems


def permits(policy: Policy, principal: Principal, spec: AgentSpec, *, held: int, whole: bool) -> str | None:
    """Why no role of `principal` lets them hold `spec`, or None when one does. A role holding `manage` permits a
    spec when its limits pass and the owner holds fewer than its `max_sessions` (`held`)."""
    reasons: list[str] = []
    for name in roles_of(policy, principal):
        role = policy.roles[name]
        if Grant.MANAGE not in role.grants:
            continue
        if role.limits is None:
            return None
        problems = spec_problems(role.limits, spec, principal.user, whole=whole)
        if role.limits.max_sessions is not None and held >= role.limits.max_sessions:
            problems.append(f"{principal.user!r} holds {held} sessions, the most {name} allows")
        if not problems:
            return None
        reasons.append(f"{name}: {'; '.join(problems)}")
    return " | ".join(reasons) if reasons else f"no role of {principal.user!r} grants manage"
