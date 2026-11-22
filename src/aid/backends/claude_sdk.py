"""Backend driving `claude -p` directly over NDJSON, so sessions get Remote Control.

One process serves every turn of the session: a prompt writes its user line and
handles NDJSON lines as they arrive until that turn's `result` line. The first
turn of a process also enables Remote Control. A process starts on the first
prompt, and again with `--resume` when it died or its permission flags changed.
`can_use_tool` prompts answer through the session permission flow, and the
bridge URLs emit as a RemoteControl event. Measured protocol facts live in
`docs/sdk-backend.md`.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

import anyio
import structlog
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from aid.backends.acp import choose_permission
from aid.backends.base import refuse_attachments
from aid.backends.permissions import PermissionWaits
from aid.env import agent_environment
from aid.mcp import MCP_CONFIG_FILE, claude_config, claude_rules, session_servers, write_private
from aid.protocol import (
    AidError,
    Output,
    PermissionChoice,
    PermissionDecider,
    PermissionDecision,
    PermissionRequest,
    RemoteControl,
    SessionTool,
    Started,
    TextDelta,
    ThoughtDelta,
    ToolCall,
)
from aid.spec import PermissionMode, tool_group
from aid.transcript import TranscriptEntry, items_from_entry

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence

    from anyio.abc import Process

    from aid.backends.base import Emit
    from aid.spec import ClaudeSdkSpec

log = structlog.get_logger(__name__)

SESSION_ID_FILE = "claude-session-id"
"""The `system init` session id, stable across processes: `--resume` continues it."""

STDERR_FILE: Final = "claude-stderr.log"
"""The running process's stderr, truncated at each start: a file needs no reader while the process idles."""

INTERRUPT_GRACE: Final = 10.0
"""Seconds an interrupted turn has to reach its `result` before aid kills the process."""

TERMINAL_STATES: Final = frozenset({"completed", "cancelled", "discarded", "refused", "unsent"})
"""`command_lifecycle` states after which a user message starts no Claude turn (2.1.346; t3code reads the same set).
`unsent` is aid's own: the write failed."""

STOP_GRACE: Final = 5.0
"""Seconds a process has to exit on closed stdin when the session stops, before aid kills it."""

SDK_OPTIONS: Final = [
    PermissionChoice(option_id="allow", name="Yes", kind="allow_once"),
    PermissionChoice(option_id="deny", name="No", kind="reject_once"),
]
"""Answers to a `can_use_tool` prompt. Kinds mirror ACP's, so `choose_permission` picks the policy answer."""


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _Delta(_Lenient):
    type: str = ""
    text: str = ""
    thinking: str = ""


class _StreamEvent(_Lenient):
    delta: _Delta | None = None


class _ToolPrompt(_Lenient):
    """A `control_request`'s request; `can_use_tool` asks about one tool call."""

    subtype: str = ""
    tool_name: str | None = None
    action_description: str | None = None
    description: str | None = None
    display_name: str | None = None
    tool_use_id: str = ""
    input: JsonValue = None

    @property
    def title(self) -> str | None:
        return self.action_description or self.description or self.display_name


class _RemoteUrls(_Lenient):
    session_url: str = ""
    connect_url: str = ""


class _ControlAnswer(_Lenient):
    """A `control_response`'s response: the bridge's answer to a request aid sent."""

    request_id: str | None = None
    subtype: str = ""
    response: _RemoteUrls | str | None = None


class _SdkLine(TranscriptEntry):
    """One NDJSON line of `claude -p --output-format stream-json`. A `user` or `assistant` line is shaped as a
    transcript entry (`tool_use_result` in snake case); the other types add the fields below."""

    session_id: str = ""
    tools: list[str] = Field(default_factory=list[str])
    event: _StreamEvent | None = None
    parent_tool_use_id: str | None = None
    request_id: str = ""
    request: _ToolPrompt | None = None
    response: _ControlAnswer | None = None
    result: JsonValue = None
    command_uuid: str = ""
    """A `command_lifecycle` line's user message, by the uuid aid gave it."""
    state: str = ""


def sdk_argv(spec: ClaudeSdkSpec, *, resume: str | None, mcp_config: str | None = None) -> list[str]:
    """`claude -p` over stream-json NDJSON, resumed when a session id is persisted. With aid's tools, aid's MCP
    server comes in `mcp_config` and its tools need no permission. Its permission prompts come to aid as
    `can_use_tool` only through `--permission-prompt-tool stdio`: without it Claude refuses them itself
    (measured 2.1.310)."""
    # Variadic options: each goes before another option, or it would take what follows too.
    mcp = ["--mcp-config", mcp_config] if mcp_config else []
    allowed, denied, asked = claude_rules(spec.tool_permissions, aid_tools=spec.aid_tools)
    argv = [
        *spec.command,
        "-p",
        *mcp,
        *(["--allowedTools", *allowed] if allowed else []),
        *(["--disallowedTools", *denied] if denied else []),
        *(["--settings", json.dumps({"permissions": {"ask": asked}})] if asked else []),
        "--verbose",
        "--output-format",
        "stream-json",
        "--include-partial-messages",
        "--input-format",
        "stream-json",
        "--permission-prompt-tool",
        "stdio",
        "--model",
        spec.model,
    ]
    if resume is not None:
        argv += ["--resume", resume]
    elif spec.fork_from is not None:
        argv += ["--resume", spec.fork_from, "--fork-session"]
    return argv


@dataclass
class _Claude:
    """One running `claude -p` process, kept across turns."""

    process: Process
    flags: list[str]
    """Its argv without `--resume`: a change means a new process."""
    stdin_lock: anyio.Lock = field(default_factory=anyio.Lock)
    """A cancel's interrupt and the turn's permission answers write from different tasks."""
    buffer: bytes = b""
    """stdout read past the last whole line."""
    remote_sent: bool = False
    turns: int = 0
    lifecycle: bool = False
    """It reports `command_lifecycle` for the user messages aid writes (msg_lifecycle_v1): a turn ends only when
    each is terminal, and a running turn may take more."""
    commands: dict[str, str] = field(default_factory=dict[str, str])
    """The running aid turn's user messages, by uuid: the last lifecycle state each reached."""

    def settled(self) -> bool:
        """Whether no user message aid wrote can start another Claude turn."""
        return not self.lifecycle or all(state in TERMINAL_STATES for state in self.commands.values())

    async def send_user(self, text: str) -> None:
        """Write a user message stamped with a uuid. Registered before the write: a reader checking `settled`
        meanwhile must see it, or a turn could end with the message still to run."""
        ident = str(uuid.uuid4())
        self.commands[ident] = "written"
        try:
            await self.send(
                {
                    "type": "user",
                    "uuid": ident,
                    "message": {"role": "user", "content": text},
                    "parent_tool_use_id": None,
                }
            )
        except BaseException:
            self.commands[ident] = "unsent"
            raise

    async def send(self, message: dict[str, JsonValue]) -> None:
        if self.process.stdin is None:
            raise AidError("sdk_failed", "claude process has no stdin")
        async with self.stdin_lock:
            await self.process.stdin.send((json.dumps(message) + "\n").encode())

    async def line(self) -> str | None:
        """The next stdout line; None at EOF."""
        if self.process.stdout is None:
            raise AidError("sdk_failed", "claude process has no stdout")
        while b"\n" not in self.buffer:
            try:
                piece = await self.process.stdout.receive()
            except anyio.EndOfStream:
                rest, self.buffer = self.buffer, b""
                return rest.decode(errors="replace") if rest.strip() else None
            self.buffer += piece
        raw, self.buffer = self.buffer.split(b"\n", 1)
        return raw.decode(errors="replace")


class ClaudeSdkBackend:
    """One SDK session: one long-lived `claude -p` process, each prompt read to its turn's `result` line."""

    def __init__(
        self,
        spec: ClaudeSdkSpec,
        state_dir: anyio.Path,
        started: Started,
        mcp_config: str | None = None,
    ) -> None:
        self._spec = spec
        self._id_file = state_dir / SESSION_ID_FILE
        self._stderr_file = state_dir / STDERR_FILE
        self._started = started
        self._mcp_config = mcp_config
        self._waits = PermissionWaits()
        self._claude: _Claude | None = None
        self._turn: anyio.CancelScope | None = None
        """The running turn's read scope: `cancel` gives it a deadline after the interrupt."""
        self._interrupted = False
        """The running turn was interrupted: it ends `cancelled`, whatever ran after."""
        self._interrupting = False
        """An interrupt waits for its `result`, under `INTERRUPT_GRACE`."""
        self._rc_id: str | None = None
        """The pending Remote Control enable's request id; its control_response carries the bridge URLs."""
        self._streamed = False
        """Text deltas streamed the content block whose finished `assistant` line comes next."""
        self._tools: list[SessionTool] = []
        """What the latest `system init` listed."""

    def started(self) -> Started:
        return self._started

    def session_tools(self) -> list[SessionTool]:
        return self._tools

    def set_permissions(self, default: PermissionMode | None, tools: dict[str, PermissionMode | None]) -> None:
        modes = dict(self._spec.tool_permissions)
        for name, mode in tools.items():
            if mode is None:
                modes.pop(name, None)
            else:
                modes[name] = mode
        update: dict[str, object] = {"tool_permissions": modes}
        if default is not None:
            update["permission"] = default
        self._spec = self._spec.model_copy(update=update)

    async def prompt(self, text: str, emit: Emit, attachments: Sequence[bytes] = ()) -> Output:
        refuse_attachments("claude-sdk", attachments)
        chunks: list[str] = []
        stop_reason: str | None = None
        self._interrupted = False
        self._interrupting = False
        self._turn = scope = anyio.CancelScope()
        try:
            with scope:
                claude, line = await self._begin_turn(text)

                async def respond(request_id: str, allow: bool) -> None:
                    behavior: dict[str, JsonValue] = (
                        {"behavior": "allow"} if allow else {"behavior": "deny", "message": "Refused in aid."}
                    )
                    await claude.send(
                        {
                            "type": "control_response",
                            "response": {"subtype": "success", "request_id": request_id, "response": behavior},
                        }
                    )

                # A turn ends at a `result` once every message aid wrote is terminal: one that came too late for
                # the last model request runs as another Claude turn, read here as part of this one.
                reason: str | None = None
                while True:
                    if (got := await self._handle_line(line, emit, chunks, respond)) is not None:
                        reason = got
                        if self._interrupting:
                            # Interrupted: what still runs is messages it took, which get their full time.
                            self._interrupting = False
                            scope.deadline = math.inf
                    if reason is not None and claude.settled():
                        stop_reason = reason
                        break
                    next_line = await claude.line()
                    if next_line is None:
                        # An exit with no `result`: a clean one ends the turn, any other fails it.
                        await self._ended(claude)
                        stop_reason = reason or "end_turn"
                        break
                    line = next_line
        finally:
            self._turn = None
            self._waits.cancel_all()
            if stop_reason is None:
                # Mid-turn and abandoned (an error, the worker's cancellation, an interrupt past its grace): what
                # the process would print next is unknown, so the next turn resumes in a new one.
                await self._stop(kill=True)
        if self._interrupted:
            stop_reason = "cancelled"
        self._interrupting = False
        return Output(output="".join(chunks), stop_reason=stop_reason or "cancelled")

    async def cancel(self) -> None:
        """Interrupt the running turn: Claude withdraws its pending asks (`control_cancel_request`) and ends the turn
        with `result` `error_during_execution`, keeping the process (measured 2.1.330). Past `INTERRUPT_GRACE` the
        turn stops reading and the process is killed."""
        self._waits.cancel_all()
        turn, claude = self._turn, self._claude
        if turn is None or claude is None or self._interrupting:
            return
        self._interrupted = self._interrupting = True
        turn.deadline = anyio.current_time() + INTERRUPT_GRACE
        with contextlib.suppress(OSError, anyio.BrokenResourceError, anyio.ClosedResourceError):
            await claude.send(
                {"type": "control_request", "request_id": uuid.uuid4().hex, "request": {"subtype": "interrupt"}}
            )

    async def steer(self, text: str) -> bool:
        """Write `text` into the running turn. Claude takes it at its next model request, or runs it as a turn of
        its own right after `result`, which this turn still reads (measured 2.1.346). Only once the process has
        shown it reports `command_lifecycle`: without that, the turn's end could not tell. A plain interrupt keeps
        a written message and runs it after the cancelled work, as a native session's Stop leaves its inbox."""
        claude = self._claude
        if self._turn is None or claude is None or not claude.lifecycle or self._interrupting:
            return False
        try:
            await claude.send_user(text)
        except OSError, anyio.BrokenResourceError, anyio.ClosedResourceError:
            log.warning("sdk_steer_unsent", exc_info=True)
            return False
        return True

    async def aclose(self) -> None:
        await self._stop(kill=False)

    async def _begin_turn(self, text: str) -> tuple[_Claude, str]:
        """Send the turn's user line and read the turn's first line: `system init` (2.1.330), or the message's
        `command_lifecycle` `queued` (2.1.346). The last turn read through its own lifecycle lines, so none is stale.

        A process that served earlier turns may have died idle, unseen until now: EOF or a broken pipe before that
        first line means the turn never began, so it goes once more to a new process resuming the session."""
        for _ in range(2):
            claude = await self._claude_for_turn()
            served = claude.turns > 0
            claude.turns += 1
            claude.commands.clear()
            first: str | None = None
            with contextlib.suppress(OSError, anyio.BrokenResourceError, anyio.ClosedResourceError):
                await claude.send_user(text)
                if not claude.remote_sent:
                    claude.remote_sent = True
                    self._rc_id = uuid.uuid4().hex
                    await claude.send(
                        {
                            "type": "control_request",
                            "request": {"subtype": "remote_control", "enabled": True},
                            "request_id": self._rc_id,
                        }
                    )
                first = await claude.line()
            if first is not None:
                return claude, first
            if not served:
                await self._ended(claude)
                raise AidError("sdk_failed", "claude exited before the turn began")
            log.info("sdk_process_gone", pid=claude.process.pid)
            await self._stop(kill=True)
        raise AidError("sdk_failed", "claude exited before the turn began, twice")

    async def _ended(self, claude: _Claude) -> None:
        """Reap an exited process; a non-zero exit raises with the tail of its stderr."""
        await self._stop(kill=False)
        if (code := claude.process.returncode) != 0:
            tail = (await self._stderr_file.read_bytes()).decode(errors="replace").strip()[-2000:]
            raise AidError("sdk_failed", f"claude exited with {code}: {tail}")

    async def _claude_for_turn(self) -> _Claude:
        """The live process, or a new one resuming the session when none lives or its flags changed."""
        flags = sdk_argv(self._spec, resume=None, mcp_config=self._mcp_config)
        claude = self._claude
        if claude is not None and claude.process.returncode is None and claude.flags == flags:
            return claude
        await self._stop(kill=claude is not None and claude.process.returncode is None)
        argv = sdk_argv(self._spec, resume=self._started.agent_session, mcp_config=self._mcp_config)
        env = agent_environment(self._spec.env, inherit=self._spec.inherit_env)
        stderr = await anyio.open_file(self._stderr_file, "wb")
        try:
            process = await anyio.open_process(argv, cwd=self._spec.cwd, env=env, stderr=stderr.wrapped)
        finally:
            await stderr.aclose()
        self._claude = _Claude(process=process, flags=flags)
        log.info("sdk_process_started", pid=process.pid, resume=self._started.agent_session)
        return self._claude

    async def _stop(self, *, kill: bool) -> None:
        """End the process: closed stdin lets Claude exit 0, `kill` or `STOP_GRACE` past that kills it."""
        claude, self._claude, self._rc_id = self._claude, None, None
        if claude is None:
            return
        process = claude.process
        with anyio.CancelScope(shield=True):
            if kill:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
            elif process.stdin is not None:
                with contextlib.suppress(OSError, anyio.BrokenResourceError, anyio.ClosedResourceError):
                    await process.stdin.aclose()
            with anyio.move_on_after(STOP_GRACE) as waited:
                await process.wait()
            if waited.cancelled_caught:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
            await process.aclose()

    def answer_permission(
        self,
        request_id: str,
        option_id: str | None,
        plugin: str | None = None,
        text: str | None = None,
        supervisor: str | None = None,
    ) -> bool:
        return self._waits.answer(request_id, option_id, plugin, text, supervisor)

    async def _handle_line(
        self,
        line: str,
        emit: Emit,
        chunks: list[str],
        respond: Callable[[str, bool], Awaitable[None]],
    ) -> str | None:
        """Handle one NDJSON line as it arrives; returns a new stop reason for a result line, else None."""
        if not line.strip():
            return None
        try:
            message = _SdkLine.model_validate_json(line)
        except ValidationError:
            log.warning("sdk_malformed_line", line=line[:200])
            return None
        match message.type:
            case "system" if message.subtype == "init":
                if message.session_id:
                    await self._id_file.write_text(message.session_id)
                    self._started = self._started.model_copy(update={"agent_session": message.session_id})
                if "tools" in message.model_fields_set:
                    self._tools = [
                        SessionTool(name=name, group=tool_group(name, "claude"), asks=False) for name in message.tools
                    ]
                return None
            case "stream_event":
                delta = message.event.delta if message.event else None
                if delta is not None and delta.type == "text_delta" and delta.text:
                    self._streamed = True
                    await emit(TextDelta(text=delta.text))
                # Claude Haiku 5.5 sends thinking deltas with no text (display "updates"): nothing to show.
                elif delta is not None and delta.type == "thinking_delta" and delta.thinking:
                    await emit(ThoughtDelta(text=delta.thinking))
                return None
            case "assistant" | "user" if message.parent_tool_use_id is not None:
                return None  # A subagent's: its own conversation, as the transcript's sidechains are.
            case "user":
                for item in items_from_entry(message):
                    if isinstance(item, ToolCall):
                        await emit(item)
                return None
            case "assistant":
                # One line per finished content block, after that block's stream events: its text is the turn's
                # output, and reaches the stream here only if no deltas carried it (an older Claude Code). A tool
                # call goes out as the transcript path turns it.
                for item in items_from_entry(message):
                    if isinstance(item, ToolCall):
                        await emit(item)
                content = message.message.content
                for block in content if isinstance(content, list) else []:
                    if block.type != "text" or not block.text:
                        continue
                    chunks.append(block.text)
                    if not self._streamed:
                        await emit(TextDelta(text=block.text))
                self._streamed = False
                return None
            case "control_request":
                if message.request is not None and message.request.subtype == "can_use_tool":
                    await self._answer_tool(message.request_id, message.request, emit, respond)
                return None
            case "command_lifecycle":
                claude = self._claude
                if claude is not None and message.command_uuid in claude.commands:
                    claude.lifecycle = True
                    claude.commands[message.command_uuid] = message.state
                return None
            case "control_response":
                if message.response is not None:
                    await self._handle_remote_response(message.response, emit)
                return None
            case "result":
                if not chunks and isinstance(message.result, str):
                    chunks.append(message.result)
                # `success` is a turn that ended on its own: every engine names that `end_turn`, and plugins
                # (forks, spawn, supervision) read it so. Error subtypes pass through.
                return "end_turn" if message.subtype in ("success", "") else message.subtype
            case _:
                return None

    async def _answer_tool(
        self,
        request_id: str,
        request: _ToolPrompt,
        emit: Emit,
        respond: Callable[[str, bool], Awaitable[None]],
    ) -> None:
        """Answer one `can_use_tool` prompt: policy at once, ask waits, then reply over stdin as control_response.

        Mirrors the ACP backend: ALLOW answers allow, DENY refuses, ASK emits a PermissionRequest and waits for an
        answer, refused after `permission_timeout`. A cancelled wait sends nothing: the interrupt behind it makes
        Claude withdraw the ask itself.
        """
        permission = PermissionRequest(
            request_id=uuid.uuid4().hex,
            tool_call_id=request.tool_use_id,
            tool_name=request.tool_name,
            title=request.title,
            input=request.input,
            options=list(SDK_OPTIONS),
            mode=self._spec.tool_permissions.get(request.tool_name or "", self._spec.permission),
        )
        await emit(permission)
        mode = permission.mode or self._spec.permission
        if mode.waits:
            refused = choose_permission(PermissionMode.DENY, permission.options)
            decision = PermissionDecision(
                request_id=permission.request_id, option_id=refused, by=PermissionDecider.TIMEOUT
            )
            with anyio.move_on_after(self._spec.permission_timeout):
                decision = await self._waits.wait(permission)
        else:
            chosen = choose_permission(mode, permission.options)
            decision = PermissionDecision(
                request_id=permission.request_id, option_id=chosen, by=PermissionDecider.POLICY
            )
        log.info(
            "permission_decided",
            tool=permission.tool_name,
            title=permission.title,
            option=decision.option_id,
            by=decision.by,
        )
        await emit(decision)
        if decision.by is PermissionDecider.CANCEL:
            return
        if request_id:
            await respond(request_id, decision.option_id == "allow")
        else:
            log.warning("sdk_permission_without_request_id", tool=permission.tool_name)

    async def _handle_remote_response(self, response: _ControlAnswer, emit: Emit) -> None:
        """The bridge's answer to this turn's Remote Control enable: emit its URLs, or log why not.

        A failed enable never fails the turn: the phone link is additive, the work stands without it.
        """
        if self._rc_id is None or response.request_id != self._rc_id or response.subtype != "success":
            return
        self._rc_id = None
        urls = response.response
        if not isinstance(urls, _RemoteUrls) or not urls.session_url:
            log.warning("sdk_remote_failed", detail=str(urls)[:200])
            return
        await emit(RemoteControl(session_url=urls.session_url, connect_url=urls.connect_url))


@asynccontextmanager
async def open_sdk(spec: ClaudeSdkSpec, state_dir: anyio.Path) -> AsyncGenerator[ClaudeSdkBackend]:
    id_file = state_dir / SESSION_ID_FILE
    session_id = (await id_file.read_text()).strip() or None if await id_file.exists() else None
    started = Started(
        pid=os.getpid(),
        agent_session=session_id,
        resumed=session_id is not None,
        agent="claude-sdk",
        model=spec.model,
    )
    mcp_config: str | None = None
    if servers := session_servers(spec, state_dir.name):
        mcp_file = state_dir / MCP_CONFIG_FILE
        await write_private(mcp_file, json.dumps(claude_config(servers)), 0o600)
        mcp_config = str(mcp_file)
    backend = ClaudeSdkBackend(spec, state_dir, started, mcp_config)
    try:
        yield backend
    finally:
        await backend.aclose()
