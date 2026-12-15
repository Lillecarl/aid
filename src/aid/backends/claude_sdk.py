"""Backend driving `claude -p` directly over NDJSON, so sessions get Remote Control.

One process serves every turn of the session, and one task reads its stdout for
its whole life, handing each line to the turn it belongs to: a prompt's, from its
user line to its turn's `result`, or a turn Claude Code started by itself (a
background task ended), which the worker opens as a turn of its own. The first
turn of a process also enables Remote Control. A process starts on the first
prompt, and again with `--resume` when it died or its permission flags changed.
`can_use_tool` prompts answer through the session permission flow, and the
bridge URLs emit as a RemoteControl event. Measured protocol facts live in
`docs/sdk-backend.md`.
"""

from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final

import anyio
import structlog
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from aid.backends.acp import choose_permission
from aid.backends.permissions import PermissionWaits
from aid.env import agent_environment
from aid.mcp import AID_TOOLS_RULE, MCP_CONFIG_FILE, claude_config, claude_rules, session_servers, write_private
from aid.protocol import (
    AidError,
    Cost,
    McpServers,
    McpServerState,
    Output,
    PermissionChoice,
    PermissionDecider,
    PermissionDecision,
    PermissionRequest,
    Question,
    QuestionOption,
    RemoteControl,
    SessionTool,
    Started,
    TextDelta,
    ThoughtDelta,
    ToolCall,
    Usage,
)
from aid.spec import PermissionMode, tool_group
from aid.transcript import TranscriptEntry, items_from_entry
from aid_agent.attachments import AttachmentStore, checked, kind_of

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence

    from anyio.abc import Process, TaskGroup

    from aid.backends.base import Emit, Waker
    from aid.protocol import AnswerPermission
    from aid.spec import ClaudeSdkSpec

    Respond = Callable[[str, dict[str, JsonValue]], Awaitable[None]]
    """Answer a control request by its id."""

log = structlog.get_logger(__name__)

SESSION_ID_FILE = "claude-session-id"
"""The `system init` session id, stable across processes: `--resume` continues it."""

RESUME_AT_FILE: Final = "claude-resume-at"
"""A rewind's target (`Output.anchor`) until a process resumed there reports `system init`: the next process
starts with `--resume-session-at` it, a worker restart included."""

USAGE_FILE: Final = "claude-usage.json"
"""The agent session's totals at its latest `result` (`_Totals`): the next turn's spend is what they grow by."""

STDERR_FILE: Final = "claude-stderr.log"
"""The running process's stderr, truncated at each start: a file needs no reader while the process idles."""

INTERRUPT_GRACE: Final = 10.0
"""Seconds an interrupted turn has to reach its `result` before aid kills the process."""

TERMINAL_STATES: Final = frozenset({"completed", "cancelled", "discarded", "refused", "unsent"})
"""`command_lifecycle` states after which a user message starts no Claude turn (2.1.346; t3code reads the same set).
`unsent` is aid's own: the write failed."""

STOP_GRACE: Final = 5.0
"""Seconds a process has to exit on closed stdin when the session stops, before aid kills it."""

CONTROL_TIMEOUT: Final = 30.0
"""Seconds a control request aid waits on (`set_model`, `set_permission_mode`, `apply_flag_settings`) has for its
answer."""

SDK_OPTIONS: Final = [
    PermissionChoice(option_id="allow", name="Yes", kind="allow_once"),
    PermissionChoice(option_id="deny", name="No", kind="reject_once"),
]
"""Answers to a `can_use_tool` prompt. Kinds mirror ACP's, so `choose_permission` picks the policy answer."""

PLAN_OPTIONS: Final = [
    PermissionChoice(option_id="allow", name="Approve plan", kind="allow_once"),
    PermissionChoice(option_id="deny", name="Keep planning", kind="reject_once"),
]
"""Answers to Claude's plan (`ExitPlanMode`)."""

EXIT_PLAN_MODE: Final = "ExitPlanMode"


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


ASK_USER_QUESTION: Final = "AskUserQuestion"


class _ClaudeOption(_Lenient):
    label: str
    description: str | None = None


class _ClaudeQuestion(_Lenient):
    question: str
    header: str | None = None
    options: list[_ClaudeOption] = []
    multi_select: bool = Field(default=False, alias="multiSelect")


class _ClaudeQuestions(_Lenient):
    questions: list[_ClaudeQuestion]


def _questions(tool_input: JsonValue) -> list[Question]:
    """AskUserQuestion's input as aid's form; empty when it is not shaped as measured (2.1.346), which then asks
    as any other tool does."""
    try:
        parsed = _ClaudeQuestions.model_validate(tool_input)
    except ValidationError:
        return []
    return [
        Question(
            question=q.question,
            header=q.header,
            options=[QuestionOption(label=o.label, description=o.description) for o in q.options],
            multi_select=q.multi_select,
        )
        for q in parsed.questions
    ]


def _deny(message: str) -> dict[str, JsonValue]:
    return {"behavior": "deny", "message": message}


def _unanswered(mode: PermissionMode, by: PermissionDecider) -> str:
    """What Claude reads when its questions go unanswered."""
    match by:
        case PermissionDecider.POLICY if mode is PermissionMode.DENY:
            why = "This session declines questions"
        case PermissionDecider.POLICY:
            why = "No one is watching to answer"
        case PermissionDecider.TIMEOUT:
            why = "Nobody answered in time"
        case PermissionDecider.SUPERVISOR:
            why = "The supervisor declined to answer"
        case _:
            why = "The person declined to answer"
    return f"{why}; proceed with your best judgment."


class _McpTool(_Lenient):
    name: str


class _McpServer(_Lenient):
    """One entry of `mcp_status`; `config` is left unread: it holds commands and can hold headers."""

    name: str
    status: str = ""
    error: str | None = None
    tools: list[_McpTool] = Field(default_factory=list[_McpTool])


class _ControlBody(_Lenient):
    """What answers to aid's control requests carry: Remote Control's URLs, `mcp_status`'s servers."""

    session_url: str = ""
    connect_url: str = ""
    mcpServers: list[_McpServer] | None = None


class _ControlAnswer(_Lenient):
    """A `control_response`'s response: the bridge's answer to a request aid sent."""

    request_id: str | None = None
    subtype: str = ""
    """`success` or `error`."""
    error: str = ""
    response: _ControlBody | str | None = None


class ModelTotals(_Lenient):
    """One model's entry in a `result` line's `modelUsage`: the agent session's running totals, subagents
    included, carried over a `--resume` (measured 2.1.346). `outputTokens` includes `thinkingTokens`."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    input_tokens: int = Field(default=0, validation_alias="inputTokens")
    output_tokens: int = Field(default=0, validation_alias="outputTokens")
    cache_read_tokens: int = Field(default=0, validation_alias="cacheReadInputTokens")
    cache_write_tokens: int = Field(default=0, validation_alias="cacheCreationInputTokens")
    thought_tokens: int = Field(default=0, validation_alias="thinkingTokens")
    cost: float = Field(default=0.0, validation_alias="costUSD")
    context_window: int | None = Field(default=None, validation_alias="contextWindow")


_COUNTS: Final = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "thought_tokens", "cost")


class _Request(_Lenient):
    """One model request in a `result`'s `usage.iterations`: the turn's last one alone (measured 2.1.346)."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


class _ResultUsage(_Lenient):
    iterations: list[_Request] = Field(default_factory=list[_Request])


class _Totals(_Lenient):
    """`USAGE_FILE`: what the agent session had spent at its latest `result`."""

    session: str | None = None
    """None: a session started fresh, whatever id Claude gives it; its totals start at zero."""
    models: dict[str, ModelTotals] = Field(default_factory=dict[str, ModelTotals])


def spent(before: dict[str, ModelTotals], after: dict[str, ModelTotals]) -> dict[str, ModelTotals] | None:
    """What each model spent between two `modelUsage` totals; None when a total shrank (another session's)."""
    result: dict[str, ModelTotals] = {}
    for model, now in after.items():
        then = before.get(model, ModelTotals())
        grown = {name: getattr(now, name) - getattr(then, name) for name in _COUNTS}
        if any(value < 0 for value in grown.values()):
            return None
        if any(grown.values()):
            result[model] = ModelTotals.model_validate(grown)
    return result


def turn_usage(spend: dict[str, ModelTotals] | None, requests: int | None, last: _SdkLine, model: str | None) -> Usage:
    """A turn's Usage: tokens and cost from `spend` (None: unknown), context from its last `result`. Context
    counts the main agent's last request whole, output included: what the next request resends."""
    window = last.model_usage.get(model or "") or (
        next(iter(last.model_usage.values())) if len(last.model_usage) == 1 else None
    )
    final = last.usage.iterations[-1] if last.usage and last.usage.iterations else None

    def total(name: str) -> int | None:
        return None if spend is None else sum(getattr(each, name) for each in spend.values())

    return Usage(
        input_tokens=total("input_tokens"),
        output_tokens=total("output_tokens"),
        cache_read_tokens=total("cache_read_tokens"),
        cache_write_tokens=total("cache_write_tokens"),
        thought_tokens=total("thought_tokens"),
        requests=requests,
        models=list(spend) if spend else ([model] if model else []),
        context_used=final.input_tokens
        + final.cache_read_input_tokens
        + final.cache_creation_input_tokens
        + final.output_tokens
        if final
        else None,
        context_size=window.context_window if window else None,
        cost=None if spend is None else Cost(amount=sum(each.cost for each in spend.values()), currency="USD"),
    )


class _SdkLine(TranscriptEntry):
    """One NDJSON line of `claude -p --output-format stream-json`. A `user` or `assistant` line is shaped as a
    transcript entry (`tool_use_result` in snake case); the other types add the fields below."""

    session_id: str = ""
    model: str = ""
    """A `system init`'s main model."""
    num_turns: int | None = None
    """A `result`'s count of the main agent's model requests in its turn."""
    usage: _ResultUsage | None = None
    model_usage: dict[str, ModelTotals] = Field(default_factory=dict[str, ModelTotals], alias="modelUsage")
    tools: list[str] = Field(default_factory=list[str])
    event: _StreamEvent | None = None
    parent_tool_use_id: str | None = None
    request_id: str = ""
    request: _ToolPrompt | None = None
    response: _ControlAnswer | None = None
    result: JsonValue = None
    command_uuid: str = ""
    """A `command_lifecycle` line's user message, by the uuid aid gave it."""
    uuid: str = ""
    """An `assistant` line's message id in Claude's transcript: `--resume-session-at` takes it."""
    state: str = ""
    summary: str = ""
    """A `task_notification`'s line about the task that ended."""


def _opens_turn(message: _SdkLine) -> bool:
    """Whether a line outside any turn means Claude started one. Between turns come only `command_lifecycle` and
    `system` task lines (`task_updated`, `task_notification`, `background_tasks_changed`); a turn Claude starts
    begins with `system init`, as a prompt's does (measured 2.1.346, every line between two turns logged)."""
    return message.type == "system" and message.subtype == "init"


def user_content(text: str, attachments: Sequence[bytes]) -> JsonValue:
    """A user message's content: `text` alone, or a text block then each attachment as an Anthropic `image` or
    `document` block. Measured 2.1.346: both reach the model, and `--resume` sends them again. The API refuses an
    empty text block, so none goes."""
    if not attachments:
        return text
    blocks: list[JsonValue] = [{"type": "text", "text": text}] if text else []
    for data in attachments:
        media = checked(data)
        source: dict[str, JsonValue] = {"type": "base64", "media_type": media, "data": base64.b64encode(data).decode()}
        blocks.append({"type": "document" if kind_of(media) == "pdf" else "image", "source": source})
    return blocks


def sdk_argv(
    spec: ClaudeSdkSpec, *, resume: str | None, mcp_config: str | None = None, resume_at: str | None = None
) -> list[str]:
    """`claude -p` over stream-json NDJSON, resumed when a session id is persisted. With aid's tools, aid's MCP
    server comes in `mcp_config` and its tools need no permission. Its permission prompts come to aid as
    `can_use_tool` only through `--permission-prompt-tool stdio`: without it Claude refuses them itself
    (measured 2.1.310)."""
    # Variadic options: each goes before another option, or it would take what follows too.
    mcp = ["--mcp-config", mcp_config] if mcp_config else []
    # Not `--channels`: Claude takes a bare `server:` entry there only for servers on Anthropic's allowlist.
    heard = [f"server:{server.name}" for server in spec.mcp_servers if server.channel]
    channels = ["--dangerously-load-development-channels", *heard] if heard else []
    _, denied, _ = claude_rules(spec.tool_permissions)
    argv = [
        *spec.command,
        "-p",
        *mcp,
        *channels,
        *(["--allowedTools", AID_TOOLS_RULE] if spec.aid_tools else []),
        *(["--disallowedTools", *denied] if denied else []),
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
        # The same session goes on from that message; its transcript keeps the later turns on a branch, and a plain
        # `--resume` after follows the new one (measured 2.1.346).
        argv += ["--resume-session-at", resume_at] if resume_at else []
    elif spec.fork_from is not None:
        argv += ["--resume", spec.fork_from, "--fork-session"]
    return argv


def live_rules(spec: ClaudeSdkSpec) -> dict[str, JsonValue]:
    """The allow and ask rules aid applies to a running process (`apply_flag_settings`), so a change needs no
    restart. Deny stays in argv (`--disallowedTools`), which hides the tool from the model; a live deny rule only
    refuses the call (measured 2.1.346). A rule in argv cannot be taken back live, so these never go there."""
    allowed, _, asked = claude_rules(spec.tool_permissions)
    return {"allow": list[JsonValue](allowed), "ask": list[JsonValue](asked)}


@dataclass
class _Control:
    """A control request aid sent, until its `control_response` comes; None when the process ended first."""

    done: anyio.Event = field(default_factory=anyio.Event)
    answer: _ControlAnswer | None = None


@dataclass
class _Claude:
    """One running `claude -p` process, kept across turns."""

    process: Process
    flags: list[str]
    """Its argv without `--resume` and `--model`: a change means a new process."""
    model: str
    """The model it runs: `--model` at start, then each `set_model` it took."""
    mode: str | None = "default"
    """Claude's permission mode: `default` at start, then each `set_permission_mode` it took; None after Claude left
    plan mode by itself (an approved plan)."""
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
    eof: anyio.Event = field(default_factory=anyio.Event)
    """Its stdout ended: the process exited, or is about to."""
    rules: dict[str, JsonValue] = field(default_factory=lambda: {"allow": [], "ask": []})
    """The `live_rules` it holds: none at start."""
    controls: dict[str, _Control] = field(default_factory=dict[str, _Control])
    """Control requests sent through `control`, by request id, until answered."""

    def settled(self) -> bool:
        """Whether no user message aid wrote can start another Claude turn."""
        return not self.lifecycle or all(state in TERMINAL_STATES for state in self.commands.values())

    async def send_user(self, content: JsonValue) -> None:
        """Write a user message stamped with a uuid. Registered before the write: a reader checking `settled`
        meanwhile must see it, or a turn could end with the message still to run."""
        ident = str(uuid.uuid4())
        self.commands[ident] = "written"
        try:
            await self.send(
                {
                    "type": "user",
                    "uuid": ident,
                    "message": {"role": "user", "content": content},
                    "parent_tool_use_id": None,
                }
            )
        except BaseException:
            self.commands[ident] = "unsent"
            raise

    async def control(self, request: dict[str, JsonValue]) -> _ControlAnswer | None:
        """Send a control request and wait for its answer, under `CONTROL_TIMEOUT`; None when stdout ends first."""
        ident = uuid.uuid4().hex
        self.controls[ident] = control = _Control()
        try:
            if self.eof.is_set():
                return None
            await self.send({"type": "control_request", "request_id": ident, "request": request})
            with anyio.fail_after(CONTROL_TIMEOUT):
                await control.done.wait()
            return control.answer
        except TimeoutError:
            raise AidError("sdk_failed", f"claude did not answer {request.get('subtype')}") from None
        finally:
            self.controls.pop(ident, None)

    def answered(self, response: _ControlAnswer) -> bool:
        """Hand a `control_response` to the `control` call that waits for it; False when none does."""
        control = self.controls.get(response.request_id or "")
        if control is None:
            return False
        control.answer = response
        control.done.set()
        return True

    def ended(self) -> None:
        self.eof.set()
        for control in self.controls.values():
            control.done.set()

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
            except anyio.EndOfStream, anyio.ClosedResourceError, anyio.BrokenResourceError:
                rest, self.buffer = self.buffer, b""
                return rest.decode(errors="replace") if rest.strip() else None
            self.buffer += piece
        raw, self.buffer = self.buffer.split(b"\n", 1)
        return raw.decode(errors="replace")


@dataclass
class _Sink:
    """One turn the reader hands lines to: a prompt's, or one Claude started by itself."""

    claude: _Claude
    emit: Emit | None = None
    chunks: list[str] = field(default_factory=list[str])
    claimed: bool = False
    """A reader of the turn is decided: a prompt, or the worker's turn for Claude's own. Whichever claims first."""
    attached: anyio.Event = field(default_factory=anyio.Event)
    """That reader holds it: lines wait for that."""
    began: anyio.Event = field(default_factory=anyio.Event)
    """A line reached it, or the process ended."""
    lined: bool = False
    done: anyio.Event = field(default_factory=anyio.Event)
    reason: str | None = None
    """The latest `result`'s stop reason. The turn ends at one once every message aid wrote is terminal."""
    before: dict[str, ModelTotals] | None = None
    """The session's totals before the turn's first `result` that carried any; None: unknown."""
    last: _SdkLine | None = None
    """The turn's latest `result` that carried totals."""
    requests: int | None = None
    anchor: str | None = None
    """The turn's latest main-thread assistant message: where a rewind to this turn's end resumes."""
    eof: bool = False
    error: Exception | None = None


class ClaudeSdkBackend:
    """One SDK session: one long-lived `claude -p` process, its stdout read for its life, turn by turn."""

    def __init__(
        self,
        spec: ClaudeSdkSpec,
        state_dir: anyio.Path,
        started: Started,
        tg: TaskGroup,
        mcp_config: str | None = None,
    ) -> None:
        self._spec = spec
        self._tg = tg
        self.woke: Waker | None = None
        self._sink: _Sink | None = None
        """The turn the reader hands lines to; None between turns."""
        self._woke_by: str | None = None
        """The latest `task_notification` between turns: what woke Claude, for the turn it starts."""
        self._held: list[_SdkLine] = []
        """`control_response` lines between turns, for the next turn to handle."""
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
        self._model: str | None = None
        """What the latest `system init` named as the main model."""
        self._totals: _Totals | None = None
        """The agent session's totals at its latest `result` (`USAGE_FILE`); None: not known."""
        self._usage_file = state_dir / USAGE_FILE
        self._resume_at_file = state_dir / RESUME_AT_FILE
        self._attachments = AttachmentStore(Path(state_dir))
        """A prompt's attachments, kept where aid web serves them from; Claude keeps its own copy in its transcript."""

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
        content: JsonValue = text
        if attachments:
            store = self._attachments
            await anyio.to_thread.run_sync(lambda: [store.put(data) for data in attachments])
            content = await anyio.to_thread.run_sync(user_content, text, attachments)
        return await self._read_turn(emit, content=content)

    async def _read_own(self, sink: _Sink, emit: Emit) -> Output:
        """The worker's reader of a turn Claude started by itself."""
        return await self._read_turn(emit, sink=sink)

    async def _read_turn(self, emit: Emit, *, content: JsonValue = None, sink: _Sink | None = None) -> Output:
        """Wait for a turn's end while the reader hands it lines: a prompt's (`content`, written here) or Claude's own
        (`sink`, opened by the reader)."""
        stop_reason: str | None = None
        self._interrupted = False
        self._interrupting = False
        self._turn = scope = anyio.CancelScope()
        try:
            with scope:
                if sink is None:
                    sink = await self._begin_turn(content or "", emit)
                else:
                    sink.emit = emit
                    sink.attached.set()
                await sink.done.wait()
                if sink.error is not None:
                    raise sink.error
                if sink.eof:
                    # An exit before the turn's end: a clean one ends the turn, any other fails it.
                    await self._ended(sink.claude)
                stop_reason = sink.reason or "end_turn"
        finally:
            self._turn = None
            self._waits.cancel_all()
            if sink is not None and self._sink is sink:
                self._sink = None
            if stop_reason is None:
                # Mid-turn and abandoned (an error, the worker's cancellation, an interrupt past its grace): what
                # the process would print next is unknown, so the next turn resumes in a new one.
                await self._stop(kill=True)
        if self._interrupted:
            stop_reason = "cancelled"
        self._interrupting = False
        if sink is not None and sink.last is not None:
            spend = None if sink.before is None else spent(sink.before, sink.last.model_usage)
            await emit(turn_usage(spend, sink.requests, sink.last, self._model))
        return Output(
            output="".join(sink.chunks) if sink else "",
            stop_reason=stop_reason or "cancelled",
            anchor=sink.anchor if sink else None,
        )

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

    async def _begin_turn(self, content: JsonValue, emit: Emit) -> _Sink:
        """Send the turn's user line and wait for the turn's first line: `system init` (2.1.330), or the message's
        `command_lifecycle` `queued` (2.1.346). A turn Claude started that the worker has not opened yet becomes
        this prompt's: Claude joins the message to it (measured 2.1.346).

        A process may die unseen between its EOF and this write: EOF before that first line means the turn never
        began, so it goes once more to a new process resuming the session."""
        for _ in range(2):
            claude = await self._claude_for_turn()
            served = claude.turns > 0
            claude.turns += 1
            sink = self._sink
            if sink is None or sink.claude is not claude or sink.claimed:
                claude.commands.clear()
                sink = self._sink = _Sink(claude=claude)
            sink.claimed = True
            sink.emit = emit
            sink.attached.set()
            with contextlib.suppress(OSError, anyio.BrokenResourceError, anyio.ClosedResourceError):
                await claude.send_user(content)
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
            await sink.began.wait()
            if sink.lined:
                return sink
            self._sink = None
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
        """The live process on the spec's model and `live_rules`, or a new one resuming the session when none lives or
        its flags changed. A process that ends meanwhile is returned as is: the turn's first write finds it gone, and
        the turn goes to a new process."""
        claude = await self._process()
        if claude.model != self._spec.model:
            answer = await claude.control({"subtype": "set_model", "model": self._spec.model})
            if answer is None:
                return claude
            if answer.subtype != "success":
                raise AidError(
                    "sdk_failed", f"claude refused the model {self._spec.model!r}: {answer.error or answer.response}"
                )
            claude.model = self._spec.model
        if claude.mode != (mode := "plan" if self._spec.plan else "default"):
            answer = await claude.control({"subtype": "set_permission_mode", "mode": mode})
            if answer is None:
                return claude
            if answer.subtype != "success":
                raise AidError(
                    "sdk_failed", f"claude refused permission mode {mode!r}: {answer.error or answer.response}"
                )
            claude.mode = mode
        rules = live_rules(self._spec)
        if claude.rules != rules:
            answer = await claude.control({"subtype": "apply_flag_settings", "settings": {"permissions": rules}})
            if answer is None:
                return claude
            if answer.subtype != "success":
                raise AidError("sdk_failed", f"claude refused the permission rules: {answer.error or answer.response}")
            claude.rules = rules
        return claude

    def set_model(self, model: str) -> None:
        self._spec = self._spec.model_copy(update={"model": model})

    def set_plan(self, plan: bool) -> None:
        self._spec = self._spec.model_copy(update={"plan": plan})

    def _running(self) -> _Claude | None:
        claude = self._claude
        if claude is None or claude.process.returncode is not None or claude.eof.is_set():
            return None
        return claude

    async def mcp_status(self) -> McpServers:
        """Claude answers mid-turn too (measured 2.1.346, during a 20 s Bash call)."""
        if (claude := self._running()) is None:
            return McpServers(running=False)
        answer = await claude.control({"subtype": "mcp_status"})
        if answer is None:
            return McpServers(running=False)
        body = answer.response
        if answer.subtype != "success" or not isinstance(body, _ControlBody) or body.mcpServers is None:
            raise AidError("mcp_failed", f"claude did not report its MCP servers: {answer.error or body}")
        return McpServers(
            running=True,
            servers=[
                McpServerState(
                    name=server.name,
                    status=server.status,
                    error=server.error,
                    tools=[tool.name for tool in server.tools],
                )
                for server in body.mcpServers
            ],
        )

    async def mcp_reconnect(self, server: str) -> None:
        if (claude := self._running()) is None:
            raise AidError("not_running", "no Claude process runs; its MCP servers connect at the next turn")
        answer = await claude.control({"subtype": "mcp_reconnect", "serverName": server})
        if answer is None:
            raise AidError("not_running", "the Claude process ended before it answered")
        if answer.subtype != "success":
            raise AidError("mcp_failed", f"claude could not reconnect {server!r}: {answer.error or answer.response}")

    async def rewind(self, anchor: str) -> None:
        """Go on from `anchor` (an earlier turn's `Output.anchor`) at the next turn: the running process ends, and
        the next resumes the session there. No turn may run."""
        if self._turn is not None:
            raise AidError("busy", "a turn runs; rewind when it ends")
        await self._resume_at_file.write_text(anchor)
        await self._stop(kill=False)

    async def _process(self) -> _Claude:
        # `--model` aside: `set_model` changes it on the running process.
        flags = sdk_argv(self._spec.model_copy(update={"model": ""}), resume=None, mcp_config=self._mcp_config)
        claude = self._claude
        if (
            claude is not None
            and claude.process.returncode is None
            and not claude.eof.is_set()
            and claude.flags == flags
        ):
            return claude
        await self._stop(kill=claude is not None and claude.process.returncode is None)
        if self._started.agent_session is None and self._spec.fork_from is None:
            self._totals = _Totals()
        elif self._totals is None and await self._usage_file.exists():
            try:
                self._totals = _Totals.model_validate_json(await self._usage_file.read_text())
            except ValidationError:
                log.warning("sdk_usage_file_unreadable", exc_info=True)
        resume_at = (await self._resume_at_file.read_text()).strip() if await self._resume_at_file.exists() else None
        argv = sdk_argv(
            self._spec, resume=self._started.agent_session, mcp_config=self._mcp_config, resume_at=resume_at
        )
        env = agent_environment(self._spec.env, inherit=self._spec.inherit_env)
        stderr = await anyio.open_file(self._stderr_file, "wb")
        try:
            process = await anyio.open_process(argv, cwd=self._spec.cwd, env=env, stderr=stderr.wrapped)
        finally:
            await stderr.aclose()
        self._claude = claude = _Claude(process=process, flags=flags, model=self._spec.model)
        self._tg.start_soon(self._read, claude)
        log.info("sdk_process_started", pid=process.pid, resume=self._started.agent_session)
        return claude

    async def _read(self, claude: _Claude) -> None:
        """The process's stdout, for its life. A line's handling that fails fails its turn, not the reader."""
        try:
            while (line := await claude.line()) is not None:
                if claude is self._claude:
                    await self._route(claude, line)
        finally:
            claude.ended()
            if (sink := self._sink) is not None and sink.claude is claude:
                sink.eof = True
                self._finish(sink)

    def _finish(self, sink: _Sink) -> None:
        if self._sink is sink:
            self._sink = None
        sink.began.set()
        sink.done.set()

    async def _route(self, claude: _Claude, line: str) -> None:
        """Hand one line to its turn, opening one for Claude's own when none runs."""
        if not line.strip():
            return
        try:
            message = _SdkLine.model_validate_json(line)
        except ValidationError:
            log.warning("sdk_malformed_line", line=line[:200])
            return
        if message.type == "control_response" and message.response is not None and claude.answered(message.response):
            return
        sink = self._sink
        if sink is None or sink.claude is not claude:
            if message.type == "system" and message.subtype == "task_notification" and message.summary:
                self._woke_by = message.summary
            if message.type == "control_response":
                self._held.append(message)  # A Remote Control answer late for its turn: the next one emits it.
            if not _opens_turn(message):
                if message.type not in ("system", "command_lifecycle", "control_response"):
                    log.info("sdk_line_between_turns", type=message.type, subtype=message.subtype)
                return
            sink = await self._own_turn(claude)
        await sink.attached.wait()
        if sink.done.is_set():
            return  # Its process was stopped before any reader took it.
        sink.lined = True
        sink.began.set()
        held, self._held = self._held, []
        reason: str | None = None
        try:
            for each in [*held, message]:
                reason = await self._handle_line(each, sink)
        except Exception as error:
            log.exception("sdk_line_failed", type=message.type)
            sink.error = error
            self._finish(sink)
            return
        if reason is not None:
            sink.reason = reason
            if self._interrupting and self._turn is not None:
                # Interrupted: what still runs is messages it took, which get their full time.
                self._interrupting = False
                self._turn.deadline = math.inf
        if sink.reason is not None and claude.settled():
            self._finish(sink)

    async def _own_turn(self, claude: _Claude) -> _Sink:
        """A turn Claude started by itself: the worker opens it, or a prompt about to start takes it."""
        claude.commands.clear()
        sink = self._sink = _Sink(claude=claude)
        woke_by, self._woke_by = self._woke_by, None

        def claim() -> bool:
            taken, sink.claimed = sink.claimed, True
            return not taken

        if self.woke is not None:
            try:
                await self.woke(woke_by, claim, partial(self._read_own, sink))
            except Exception:
                log.exception("sdk_woke_failed")
        return sink

    async def _stop(self, *, kill: bool) -> None:
        """End the process: closed stdin lets Claude exit 0, `kill` or `STOP_GRACE` past that kills it."""
        claude, self._claude, self._rc_id = self._claude, None, None
        if claude is None:
            return
        if (sink := self._sink) is not None and sink.claude is claude:
            sink.eof = True
            sink.attached.set()  # A reader parked on a turn nobody took moves on, and sees it done.
            self._finish(sink)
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

    def answer_permission(self, answer: AnswerPermission) -> bool:
        return self._waits.answer(answer)

    async def _handle_line(self, message: _SdkLine, sink: _Sink) -> str | None:
        """Handle one NDJSON line of `sink`'s turn; returns a new stop reason for a result line, else None."""
        if sink.emit is None:
            raise RuntimeError("a turn's line before its reader took it")
        emit, chunks, claude = sink.emit, sink.chunks, sink.claude

        async def respond(request_id: str, behavior: dict[str, JsonValue]) -> None:
            await claude.send(
                {
                    "type": "control_response",
                    "response": {"subtype": "success", "request_id": request_id, "response": behavior},
                }
            )

        match message.type:
            case "system" if message.subtype == "init":
                if message.session_id:
                    await self._id_file.write_text(message.session_id)
                    self._started = self._started.model_copy(update={"agent_session": message.session_id})
                # Resumed there: from now on the session's own end is the place to go on from.
                await self._resume_at_file.unlink(missing_ok=True)
                if message.model:
                    self._model = message.model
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
                sink.anchor = message.uuid or sink.anchor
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
                    if message.request.tool_name == EXIT_PLAN_MODE:
                        await self._answer_plan(message.request_id, message.request, emit, respond, claude)
                    elif message.request.tool_name == ASK_USER_QUESTION and (
                        questions := _questions(message.request.input)
                    ):
                        await self._ask_questions(message.request_id, message.request, questions, emit, respond)
                    else:
                        await self._answer_tool(message.request_id, message.request, emit, respond)
                return None
            case "command_lifecycle":
                if message.command_uuid in claude.commands:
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
                await self._count(message, sink)
                # `success` is a turn that ended on its own: every engine names that `end_turn`, and plugins
                # (forks, spawn, supervision) read it so. Error subtypes pass through.
                return "end_turn" if message.subtype in ("success", "") else message.subtype
            case _:
                return None

    async def _count(self, message: _SdkLine, sink: _Sink) -> None:
        """Fold a `result`'s totals into its turn, and keep them as the session's baseline for the next."""
        if message.num_turns is not None:
            sink.requests = (sink.requests or 0) + message.num_turns
        if not message.model_usage:
            return  # What this part spent shows in the next result's totals.
        if sink.last is None:
            totals = self._totals
            known = totals is not None and totals.session in (None, message.session_id)
            sink.before = totals.models if known and totals is not None else None
        sink.last = message
        self._totals = _Totals(session=message.session_id or None, models=message.model_usage)
        await self._usage_file.write_text(self._totals.model_dump_json())

    async def _answer_tool(
        self,
        request_id: str,
        request: _ToolPrompt,
        emit: Emit,
        respond: Respond,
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
        decision = await self._decide(permission, emit)
        if decision.by is PermissionDecider.CANCEL:
            return
        if request_id:
            await respond(
                request_id, {"behavior": "allow"} if decision.option_id == "allow" else _deny("Refused in aid.")
            )
        else:
            log.warning("sdk_permission_without_request_id", tool=permission.tool_name)

    async def _answer_plan(
        self, request_id: str, request: _ToolPrompt, emit: Emit, respond: Respond, claude: _Claude
    ) -> None:
        """Claude's plan (`ExitPlanMode`) as a card a person approves, whatever the session's mode unless
        `tool_permissions` names the tool. Approved, Claude leaves plan mode and acts in this turn (measured
        2.1.346), so the next turn sets plan mode again; refused, it keeps planning, the person's words as
        feedback."""
        plan = request.input.get("plan") if isinstance(request.input, dict) else None
        waits = self._spec.permission if self._spec.permission.waits else PermissionMode.ASK
        permission = PermissionRequest(
            request_id=uuid.uuid4().hex,
            tool_call_id=request.tool_use_id,
            tool_name=EXIT_PLAN_MODE,
            title="Claude's plan",
            input=request.input,
            options=list(PLAN_OPTIONS),
            mode=self._spec.tool_permissions.get(EXIT_PLAN_MODE, waits),
            plan=plan if isinstance(plan, str) else None,
        )
        decision = await self._decide(permission, emit)
        if decision.by is PermissionDecider.CANCEL:
            return
        if decision.option_id == "allow":
            claude.mode = None
            await respond(request_id, {"behavior": "allow"})
            return
        said = f" They said: {decision.text}" if decision.text else ""
        await respond(request_id, _deny(f"The person did not approve the plan. Keep planning.{said}"))

    async def _decide(self, permission: PermissionRequest, emit: Emit) -> PermissionDecision:
        """Emit `permission` and decide it: by policy at once, or by whoever answers a waiting mode, refused after
        `permission_timeout`. A cancelled wait comes back `by` cancel: the interrupt behind it makes Claude
        withdraw the ask itself, so nothing is answered."""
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
        return decision

    async def _ask_questions(
        self,
        request_id: str,
        request: _ToolPrompt,
        questions: list[Question],
        emit: Emit,
        respond: Respond,
    ) -> None:
        """Claude's AskUserQuestion as a form a person answers. Answers go back as `updatedInput.answers`, by
        question text, a multi-select's picks joined by ", " (Claude reads the string as given, measured 2.1.346);
        everything else is a deny whose message Claude reads."""
        mode = self._spec.tool_permissions.get(ASK_USER_QUESTION, self._spec.permission)
        permission = PermissionRequest(
            request_id=uuid.uuid4().hex,
            tool_call_id=request.tool_use_id,
            tool_name=ASK_USER_QUESTION,
            title=questions[0].question if len(questions) == 1 else f"{len(questions)} questions",
            input=request.input,
            options=[],
            mode=mode,
            questions=questions,
        )
        await emit(permission)
        decision = PermissionDecision(request_id=permission.request_id, option_id=None, by=PermissionDecider.POLICY)
        if mode.waits:
            decision = decision.model_copy(update={"by": PermissionDecider.TIMEOUT})
            with anyio.move_on_after(self._spec.permission_timeout):
                decision = await self._waits.wait(permission)
        await emit(decision)
        if decision.by is PermissionDecider.CANCEL or not request_id:
            return
        if decision.answers:
            updated = dict(request.input) if isinstance(request.input, dict) else {}
            updated["answers"] = {key: answer.joined() for key, answer in decision.answers.items()}
            await respond(request_id, {"behavior": "allow", "updatedInput": updated})
            return
        await respond(request_id, _deny(_unanswered(mode, decision.by)))

    async def _handle_remote_response(self, response: _ControlAnswer, emit: Emit) -> None:
        """The bridge's answer to this turn's Remote Control enable: emit its URLs, or log why not.

        A failed enable never fails the turn: the phone link is additive, the work stands without it.
        """
        if self._rc_id is None or response.request_id != self._rc_id or response.subtype != "success":
            return
        self._rc_id = None
        urls = response.response
        if not isinstance(urls, _ControlBody) or not urls.session_url:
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
    async with anyio.create_task_group() as tg:
        backend = ClaudeSdkBackend(spec, state_dir, started, tg, mcp_config)
        try:
            yield backend
        finally:
            await backend.aclose()
            tg.cancel_scope.cancel()
