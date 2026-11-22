"""Forks: a session calls `fork(instructions)` and goes on working; a copy of it does only what the instructions
ask, and its answer comes back to the session as a message, which wakes it.

The copy is a session of its own, `<parent>.fork-<hex>`, holding the parent's conversation as it stands inside the
`fork` call: a native session's snapshot (`Coding.snapshot`), or a Claude Code session's conversation (claude-sdk, claude-tty), resumed
with `--fork-session`. Its requests start with the parent's, so the provider's prompt cache carries the shared
prefix: the fork reads a side question in full and the parent keeps only the answer. The fork is deleted once it
answers, fails or is cancelled. Bundled and on by default (`autostart`).

A person forks a session with `person_fork` (operator only; the page's /fork and /btw): `<parent>.branch-<hex>`
with every tool, or `<parent>.btw-<hex>` reading only. Those stay, as tabs of their parent, until deleted.
"""

from __future__ import annotations

import json
import re
import secrets
from typing import TYPE_CHECKING, Final

import anyio
import structlog

import aid
from aid.paths import default_paths
from aid.protocol import AidError, GetSpec, Output, TurnError, Usage
from aid.spec import AgentSpecAdapter, ClaudeSdkSpec, ClaudeTtySpec, NativeSpec, PermissionMode

if TYPE_CHECKING:
    from anyio.abc import TaskGroup
    from pydantic import JsonValue

log = structlog.get_logger(__name__)

PLUGIN: Final = "forks"
FORK_NAME: Final = re.compile(r"\.fork-[0-9a-f]{6}$")
PARENT_CHARS: Final = 52
"""Characters of the parent's name a fork keeps: with `.fork-` and six hex digits it fits the 64 of a name."""
CLEANUP_TIMEOUT: Final = 10.0
PREAMBLE: Final = (
    "You are a fork of this session, started by this `fork` call. Do only what its instructions ask, then end "
    "your turn with only the answer they ask for: that text goes back to the parent session as a message. Do "
    "not continue the parent's other work, and do not call `fork`."
)


HISTORY_FILE: Final = "history.json"
"""The native engine's history in a session dir (`aid.backends.native.HISTORY_FILE`, which the daemon hosting this
plugin must not import: it pulls in the agent loop)."""
CLAUDE_SESSION_FILE: Final = "claude-session-id"
"""A Claude Code session's id (`SESSION_ID_FILE` of `aid.backends.claude_sdk` and `claude_tty`), written once Claude
names it. Not `SessionStatus.agent_session`: a claude-sdk worker's start records that before Claude names it."""
PERSON_PARENT_CHARS: Final = 50
"""A person's fork, `<parent>.branch-<hex>` or `<parent>.btw-<hex>`: 50 characters of the parent fit the 64 of a
name. Never `.fork-`, which `run` treats as an agent's fork left over and deletes."""
PERSON_SUFFIX: Final = {"fork": "branch", "btw": "btw"}
BTW_NATIVE_TOOLS: Final = ("ls", "read", "outline", "search", "skill", "list_sessions")
"""All a native /btw is offered: it reads and answers. `compact` comes regardless (`SELF_TOOLS`)."""
BTW_CLAUDE_DENIED: Final = ("Bash", "Edit", "Write", "MultiEdit", "NotebookEdit", "Task", "Agent", "KillShell")
"""Claude Code's tools that change things or start agents that could: denied, they leave the model's list."""


def btw_tools(ceiling: list[str] | None) -> list[str]:
    """The read tools a /btw of a native session with `ceiling` is offered: none its parent was not."""
    if ceiling is None:
        return list(BTW_NATIVE_TOOLS)
    return [tool for tool in BTW_NATIVE_TOOLS if any(re.fullmatch(pattern, tool) for pattern in ceiling)]


async def _seed(session: str, name: str) -> str | None:
    """A copy of the native session's engine history as it is now, for the fork to start from; None if it has none.
    A running turn is not in it yet: the fork starts from the last turn that ended."""
    paths = default_paths()
    source = anyio.Path(paths.session_dir(session)) / HISTORY_FILE
    if not await source.exists():
        return None
    seeds = anyio.Path(paths.plugin_dir(PLUGIN)) / "seeds"
    await seeds.mkdir(parents=True, exist_ok=True)
    seed = seeds / f"{name}.json"
    await seed.write_bytes(await source.read_bytes())
    return str(seed)


async def _claude_session(session: str) -> str:
    """The Claude session a claude-sdk session's fork resumes a copy of."""
    found = anyio.Path(default_paths().session_dir(session)) / CLAUDE_SESSION_FILE
    if not await found.exists() or not (agent_session := (await found.read_text()).strip()):
        raise AidError("nothing_to_fork", f"{session!r} has no Claude conversation yet")
    return agent_session


def is_fork(name: str) -> bool:
    return FORK_NAME.search(name) is not None


def answer_text(name: str, output: Output) -> str:
    text = output.output if isinstance(output.output, str) else json.dumps(output.output)
    if output.stop_reason != "end_turn":
        return f"Fork {name} stopped ({output.stop_reason}) before it finished. Its last words:\n{text}"
    return text or "(the fork answered with no text)"


def parents_usage(name: str, usage: Usage) -> Usage:
    """The fork's turn as its parent records it. Its context gauge measures the fork, not the parent."""
    return usage.model_copy(update={"agent": f"fork {name}", "context_used": None, "context_size": None})


@aid.mcptool
async def fork(instructions: str) -> str:
    """Hand a narrow side task to a copy of yourself, and keep working. The copy sees this conversation so
    far, does only what `instructions` ask (look something up, read files, check a claim), and its answer
    arrives later as a message from it, which wakes you if you stopped. Ask for exactly what you need back,
    as short as will do: the point is to keep the detail out of your own context."""
    from aid.coding import CODING  # noqa: PLC0415 -- the daemon hosts this plugin and need not load the coding tools

    # A native session snapshots its running turn here. Elsewhere (Claude Code's MCP server) there is no snapshot:
    # the plugin forks the caller's Claude session itself, whose transcript holds the turn so far.
    coding = CODING.get(None)
    snapshot = await coding.snapshot(PREAMBLE) if coding is not None and coding.snapshot is not None else None
    async with aid.connect() as client:
        args: dict[str, JsonValue] = {"instructions": instructions}
        if snapshot is not None:
            args["snapshot"] = str(snapshot)
        try:
            name = await client.call_plugin(PLUGIN, "fork", **args)
        except AidError as error:
            raise aid.ModelRetry(f"fork failed: {error.message}") from None
    return f"Fork {name} started. Its answer arrives as a message from it; carry on meanwhile."


class Forks(aid.Plugin):
    """Short-lived forks of native sessions, from the `fork` tool."""

    grants = frozenset(
        {aid.Grant.READ, aid.Grant.PROMPT, aid.Grant.MESSAGE, aid.Grant.MANAGE, aid.Grant.SUPERVISE, aid.Grant.PRIVATE}
    )

    def __init__(self) -> None:
        self._client: aid.Client | None = None
        self._tg: TaskGroup | None = None

    async def run(self, client: aid.Client) -> None:
        self._client = client
        for info in await client.sessions():
            if info.parent is not None and is_fork(info.name):
                await self._recover(info.parent, info.name)
        async with anyio.create_task_group() as tg:
            self._tg = tg
            await anyio.sleep_forever()

    async def call(self, caller: str | None, method: str, args: dict[str, JsonValue]) -> JsonValue:
        if method not in ("fork", "person_fork"):
            raise AidError("unknown_method", f"forks has no method {method!r}")
        if self._client is None or self._tg is None:
            raise AidError("not_running", "forks is not running")
        if method == "person_fork":
            if caller is not None:
                raise AidError("forbidden", "only a person forks a session this way; agents call the fork tool")
            return await self._person_fork(self._client, args)
        if caller is None:
            raise AidError("forbidden", "only a session can fork itself")
        snapshot, instructions = args.get("snapshot"), args.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip() or not isinstance(snapshot, str | None):
            raise AidError("bad_args", "fork takes instructions, and a native session its snapshot path")
        parent = AgentSpecAdapter.validate_python(await self._client.call(GetSpec(session=caller)))
        if parent.parent is not None:
            raise AidError("forbidden", "a session that works for another cannot fork")
        update: dict[str, object] = {"parent": caller, "supervisor": None}
        match parent:
            case NativeSpec() if snapshot is not None:
                update["seed_history"] = snapshot
            case ClaudeSdkSpec() | ClaudeTtySpec():
                # Claude Code holds the conversation: the fork resumes a copy of it, as far as this call.
                update["fork_from"] = await _claude_session(caller)
                instructions = f"{PREAMBLE}\n\n{instructions}"
            case _:
                raise AidError("unsupported", "ACP sessions cannot fork; native and Claude Code ones can")
        name = f"{caller[:PARENT_CHARS]}.fork-{secrets.token_hex(3)}"
        await self._client.create(name, parent.model_copy(update=update))
        self._tg.start_soon(self._answer, caller, name, instructions)
        return name

    async def _person_fork(self, client: aid.Client, args: dict[str, JsonValue]) -> str:
        """A copy of `session` that a person talks to, as a tab of it: `fork` with every tool, `btw` reading only.
        It stays until deleted; nothing goes back to the parent unless the person sends it."""
        session, mode = args.get("session"), args.get("mode", "fork")
        if not isinstance(session, str) or mode not in PERSON_SUFFIX:
            raise AidError("bad_args", "person_fork takes a session and a mode, fork or btw")
        parent = AgentSpecAdapter.validate_python(await client.call(GetSpec(session=session)))
        name = f"{session[:PERSON_PARENT_CHARS]}.{PERSON_SUFFIX[mode]}-{secrets.token_hex(3)}"
        update: dict[str, object] = {"parent": session, "supervisor": None}
        match parent:
            case NativeSpec():
                update["seed_history"] = await _seed(session, name)
                if mode == "btw":
                    update["tools"] = btw_tools(parent.tools)
            case ClaudeSdkSpec() | ClaudeTtySpec():
                update["fork_from"] = await _claude_session(session)
                if mode == "btw":
                    denied = dict.fromkeys(BTW_CLAUDE_DENIED, PermissionMode.DENY)
                    update["tool_permissions"] = {**parent.tool_permissions, **denied}
                    if isinstance(parent, ClaudeSdkSpec):
                        update["permission"] = PermissionMode.DENY
            case _:
                raise AidError("unsupported", f"{parent.kind} sessions cannot fork: native and Claude Code ones can")
        await client.create(name, parent.model_copy(update=update))
        return name

    async def _answer(self, parent: str, name: str, instructions: str) -> None:
        client = self._client
        assert client is not None
        text = f"Fork {name} ended without an answer."
        usage: Usage | None = None
        try:
            async for event in client.session(name).stream(instructions):
                match event:
                    case Usage():
                        usage = parents_usage(name, event)
                    case Output():
                        text = answer_text(name, event)
                    case _:
                        pass
        except AidError as error:
            text = f"Fork {name} failed: {error.code}: {error.message}"
        finally:
            with anyio.move_on_after(CLEANUP_TIMEOUT, shield=True):
                await self._finish(parent, name, text, usage)

    async def _recover(self, parent: str, name: str) -> None:
        """A fork this plugin's last run left behind: the daemon or the plugin restarted while it ran, or before
        its answer went out. Its recorded turn, if it ended, is still the answer; else the parent hears it is lost."""
        client = self._client
        assert client is not None
        text = (
            f"Fork {name} was lost: aid restarted before it answered. Whatever it did is unknown; "
            "fork again if you still need the answer."
        )
        usage: Usage | None = None
        ended = False
        try:
            entries = (await client.session(name).history(limit=1000)).entries
        except AidError as error:
            log.warning("fork_history_unread", fork=name, code=error.code)
            entries = []
        for entry in entries:
            match entry.item:
                case Usage(agent=None) as turn:
                    usage = parents_usage(name, turn)
                case Output() as output:
                    text, ended = answer_text(name, output), True
                case TurnError(code=code, message=message):
                    text, ended = f"Fork {name} failed: {code}: {message}", True
                case _:
                    pass
        log.info("fork_recovered", fork=name, parent=parent, ended=ended)
        await self._finish(parent, name, text, usage)

    async def _finish(self, parent: str, name: str, text: str, usage: Usage | None) -> None:
        client = self._client
        assert client is not None
        try:
            await client.send_message(parent, text, sender=name, usage=usage)
        except AidError as error:
            log.warning("fork_answer_undelivered", fork=name, parent=parent, code=error.code)
        try:
            await client.session(name).delete()
        except AidError as error:
            log.warning("fork_delete_failed", fork=name, code=error.code)
