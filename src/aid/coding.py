"""Tools for native agents that work on code: read files, edit them through pyedit, run processes through pyrun.

    import aid
    from aid_agent.agent import Agent

    class Coder(aid.AgentDefinition):
        \"\"\"Changes code in its session's directory.\"\"\"

        def build(self) -> Agent:
            return Agent("deepseek/deepseek-flash", toolsets=[aid.coding_tools])

Each aid session has one `Coding`: its directory, a pyedit session holding edits until `apply_edits`, a pyrun store
for what `python` runs, a persistent shell for what `shell` runs, and the session's permission mode. The worker
sets it for each turn (`CODING`). Edits run in aid's own process through pyedit's library, so no code the agent
writes runs there; `python` scripts run in a child process, and every command they start asks the permission mode
first. `shell` commands run in one bash held for the session, each asking permission as written.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import inspect
import io
import json
import linecache
import os
import re
import shlex
import sys
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import anyio
import anyio.to_thread
import structlog
from pyedit.session import EditSession  # pyright: ignore[reportMissingTypeStubs] -- annotated, no py.typed
from shellous import ResultError, Runner, sh

import pyrun
from aid.confine import inside
from aid.protocol import (
    AidError,
    PermissionChoice,
    PermissionDecider,
    PermissionDecision,
    PermissionRequest,
    ToolCall,
    ToolDiff,
    clip,
)
from aid.removals import Outcome, PlanStatus, PlanStore, Removal, RemovalPreview, git_state
from aid.removals import execute as execute_removal
from aid.removals import plan as plan_removal
from aid.removals import preview as removal_preview
from aid.sandbox import bwrap_argv
from aid.spec import PermissionMode, match_hook, named_mode
from aid_agent.agent import ModelRetry, RunContext, Tool, Toolset
from aid_agent.attachments import ToolAttachment, checked, media_type
from pyrun.host import run_script
from pyrun.scope import Scope
from pyrun.script import FILENAME as SCRIPT_FILENAME
from pyrun.script import script_frames
from pyrun.shell import SHELL_ARGV, ShellResult, ShellSession

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator

    from pydantic import JsonValue

    from aid.backends.base import Emit, Notifier
    from aid.backends.permissions import PermissionWaits
    from aid.spec import Hook, Sandbox
    from aid_models.decisions import Decider
    from pyrun import Command
    from pyrun.files import FileAccess

log = structlog.get_logger(__name__)

READ_LIMIT: Final = 2000
SCRIPT_TIME_LIMIT: Final = 600.0
SHELL_TIME_LIMIT: Final = 600.0
OUTPUTS_DIR: Final = "outputs"
SPILL_LIMIT: Final = 32_000
"""Characters of a tool result sent to the model; the rest lives in a content-addressed file under the
session's outputs directory, named by the result. The head plus the path is stable across turns, so the
prefix cache holds, and nothing is lost: the model reads the file with `read`."""
YES, ALWAYS, NO = "yes", "always", "no"
BACKGROUND_DIR: Final = "background"
TASK_POLL: Final = 0.2
"""Seconds between polls while task_output waits."""
TASK_TAIL: Final = 30
"""Output lines a running task's report carries; finished tasks report all of it (spilled past the limit)."""
MATCH_FIRES_PER_POLL: Final = 20
"""Matching lines one pattern watch reports per poll; the rest collapse into one overflow note. A spewing
task must not flood the session's turns."""
MATCH_LINE_LIMIT: Final = 1000
"""Characters of one matched line a notification carries; the full line waits in task_output."""
SEARCH_LIMIT: Final = 100
SEARCH_SECONDS: Final = 30.0
"""A search stops here and says so: it runs in the edit thread, which every other edit tool waits on."""
SEARCH_FILE_BYTES: Final = 4 << 20
SEARCH_LINE_CHARS: Final = 4000
"""Longer lines are skipped: minified bundles drown the results, and `re` backtracking grows with the line."""
SEARCH_SHOWN_CHARS: Final = 300
# A pyrun record, as a report names it: `<scope>.<n>/stdout`, or a scope's own file, `<scope>/printed`.
_RECORD = re.compile(r"^(?P<scope>[0-9a-f]{6})(?:\.(?P<n>\d+))?/(?P<file>[\w.]+)$")
PYTHON_READ: Final = "python:read"
PYTHON_WRITE: Final = "python:write"
"""What a `python` script reads or writes outside the session's directory (`pyrun.files`): asked under these."""


def asking_names(tools: Iterable[Tool]) -> frozenset[str]:
    return frozenset(name for tool in tools if tool.asks for name in (tool.name, *tool.permissions))


@dataclass
class BackgroundTask:
    """A process the session started and did not wait for. Its output files live under the session's store,
    so `read` reaches them; the runner stays open until the task is reaped, and reaping records how it ended."""

    id: str
    argv: list[str]
    runner: Runner
    stdout_file: Path
    stderr_file: Path
    time_limit: float | None
    deadline: float | None
    """When the time limit runs out; shellous's own timeout stays off, since it cancels the task that
    started the runner, which long outlives a background start."""
    started: float
    finished: float | None = None
    exit_code: int | None = None
    timed_out: bool = False
    stopped: bool = False
    reaped: bool = False


@dataclass
class Condition:
    """When a watched task wakes the session. Terminal kinds fire once at the task's end; live kinds fire
    while it runs. Every kind dies with the task: a terminal task retires its watches, firing the terminal
    ones. Judgment only — `evaluate` takes what the loop saw and returns what fires, so it stays pure and a
    new kind is match plus render, with no loop changes."""

    kind: Literal["ended", "failed", "pattern", "running_after"]
    codes: tuple[int, ...] = ()
    """`failed` fires on these exits; empty means any unclean end: timed out, stopped, or non-zero."""
    pattern: str = ""
    """`pattern` fires on every output line it matches, as a `re` search."""
    stream: Literal["stdout", "stderr", "either"] = "either"
    """Where `pattern` looks."""
    after: float = 0.0
    """`running_after` fires once, when the task is still running this many seconds past arming."""

    def describe(self) -> str:
        """The watch in one phrase, for permits, listings, and arm answers."""
        if self.kind == "ended":
            return "its end"
        if self.kind == "failed":
            wants = f"exit {', '.join(map(str, self.codes))}" if self.codes else "an unclean end"
            return f"{wants}"
        if self.kind == "pattern":
            return f"every line matching {self.pattern!r} on {self.stream}"
        return f"still running {self.after:g}s after arming"

    def wants_output(self) -> bool:
        """Only pattern watches read output files every poll; the rest judge the task's state."""
        return self.kind == "pattern"

    def evaluate(self, view: WatchView) -> tuple[list[Firing], bool]:
        """Report firings this poll saw, and whether the watch retires. Terminal watches fire once at the
        task's end, failed ones moot when the end was clean; pattern watches fire per matching line while the
        task runs; running_after fires once past its age. A terminal task retires every watch."""
        if self.kind == "pattern":
            hits = [Firing(kind="pattern", line=line) for line in view.lines if re.search(self.pattern, line.text)]
            return hits, view.ended
        if self.kind == "running_after":
            if view.ended:
                return [], True
            if view.age >= self.after:
                return [Firing(kind="running_after", age=view.age)], True
            return [], False
        if not view.ended:
            return [], False
        if self.kind == "failed" and not self._failed(view):
            return [Firing(kind="failed_moot")], True
        return [Firing(kind=self.kind)], True

    def _failed(self, view: WatchView) -> bool:
        if self.codes:
            return view.exit_code in self.codes
        return view.timed_out or view.stopped or view.exit_code != 0

    @classmethod
    def parse(
        cls,
        on: str,
        pattern: str | None,
        stream: str,
        after: float | None,
        codes: list[int] | None,
    ) -> Condition:
        """The arm's parameters as a Condition, or why they do not form one. Each condition takes only its
        own: stray parameters fail fast instead of watching something unasked."""
        if on not in ("ended", "failed", "pattern", "running_after"):
            raise AidError("unknown_watch", f"watch {on!r} with on ended, failed, pattern, or running_after")
        if stream not in ("stdout", "stderr", "either"):
            raise AidError("unknown_stream", f"watch {stream!r} on stdout, stderr, or either")
        if on == "pattern":
            if not pattern:
                raise AidError("no_pattern", "a pattern watch needs a pattern")
            if after is not None or codes is not None:
                raise AidError("stray_params", "a pattern watch takes only pattern and stream")
            try:
                re.compile(pattern)
            except re.error as error:
                raise AidError("bad_pattern", f"{pattern!r} does not compile: {error}") from error
            return cls(kind="pattern", pattern=pattern, stream=stream)
        if on == "running_after":
            if after is None or after <= 0:
                raise AidError("no_after", "a running_after watch needs after, in seconds past arming")
            if pattern is not None or codes is not None:
                raise AidError("stray_params", "a running_after watch takes only after")
            return cls(kind="running_after", after=after)
        if on == "failed":
            if pattern is not None or after is not None:
                raise AidError("stray_params", "a failed watch takes only codes")
            return cls(kind="failed", codes=tuple(codes or ()))
        if pattern is not None or after is not None or codes is not None:
            raise AidError("stray_params", "an ended watch takes no parameters")
        return cls(kind="ended")


@dataclass
class Line:
    """One new output line since the last poll, and which stream wrote it."""

    stream: str
    text: str


@dataclass
class WatchView:
    """What the loop saw this poll: how the task stands, and its new output lines."""

    ended: bool
    exit_code: int | None
    timed_out: bool
    stopped: bool
    elapsed: float
    age: float
    """Seconds since the watch armed."""
    lines: list[Line]


@dataclass
class Firing:
    """One notification a poll owes: what fired, and the payload its rendering needs."""

    kind: Literal["ended", "failed", "failed_moot", "pattern", "running_after"]
    line: Line | None = None
    age: float = 0.0


@dataclass
class Monitor:
    """A watched background task, and when it wakes the session — a new turn when the loop is idle, the next
    turn when one runs. Watches live with their task and die with it; the agent stops one early with
    monitor_stop. Terminal watches fire once at the task's end; pattern watches fire on every matching line
    while it runs."""

    id: str
    task_id: str
    condition: Condition
    armed_at: float
    offsets: dict[str, int] = field(default_factory=dict[str, int])
    """Bytes of each stream's file already scanned; cursors start at zero, so output written before arming
    counts once on the first poll."""
    carries: dict[str, bytes] = field(default_factory=dict[str, bytes])
    """A stream's last line without its newline yet; the next poll's bytes complete it."""


@dataclass(frozen=True)
class Verdict:
    """A permission answer: whether the call may run, and the words its answerer gave with it."""

    allowed: bool
    said: str | None = None
    """`The supervisor said: …`, `aid's <plugin> check said: …` or `The person said: …`; None when nobody gave
    words."""

    def refusal(self, outcome: str) -> str:
        """What a refused tool returns: its outcome, then why, so the agent can act on the reason."""
        return f"not allowed: {outcome}. {self.said}" if self.said else f"not allowed: {outcome}"


@dataclass
class Coding:
    cwd: Path
    store: Path
    """Where `python` scripts are recorded: the session's `runs` directory."""
    outputs: Path
    """Where oversize tool results spill: content-addressed files the model reads back with `read`."""
    mode: PermissionMode
    """The mode of tools in `asking` that `overrides` does not name."""
    timeout: float
    waits: PermissionWaits
    autoselect_after: float = 240.0
    """Seconds an `ask_user` question with a recommended option waits for a person before it picks it."""
    hooks: tuple[Hook, ...] = ()
    """Pre-tool gates: the first hook whose tool fits and whose match finds the call's text refuses it."""
    overrides: dict[str, PermissionMode] = field(default_factory=dict[str, PermissionMode])
    """Modes by tool name, `NativeSpec.tool_permissions`; a person changes them while the worker runs."""
    asking: frozenset[str] = field(
        default_factory=lambda: asking_names(t for t in coding_tools.tools if isinstance(t, Tool))
    )
    """Names that follow `mode` when unset: tools that ask for themselves (`Tool.asks`) and their further
    `permissions`; the backend sets the session's."""
    edits: EditSession = field(init=False)
    emit: Emit | None = None
    """The running turn's; the worker sets it before each turn."""
    always: set[str] = field(default_factory=set[str])
    """Programs a person allowed for the rest of the session."""
    tasks: dict[str, BackgroundTask] = field(default_factory=dict[str, BackgroundTask])
    """Background tasks started this session, by id. They outlive their turn, and die with the worker."""
    task_seq: int = 0
    monitors: dict[str, Monitor] = field(default_factory=dict[str, Monitor])
    """Watches by id. The watch loop judges each poll and forgets what retires; a task's end retires its own."""
    monitor_seq: int = 0
    monitor_event: anyio.Event = field(default_factory=anyio.Event)
    """Set whenever `monitors` gains an entry; the watch loop waits on it when nothing is watched."""
    shell: ShellSession | None = None
    """The session's shell, started by the first `shell` call. `cd` and the environment persist between
    calls; it dies with the worker, or sooner on a timeout, which the next call reports as a reset."""
    sandbox: Sandbox | None = None
    """`NativeSpec.sandbox`: what the tools start runs under bwrap; the worker checked it runs."""
    compact: Callable[[str], Awaitable[str]] | None = None
    """Summarize the conversation into a digest; the worker sets it per session, and `compact` calls it."""
    snapshot: Callable[[str], Awaitable[Path]] | None = None
    """Write the conversation as it stands inside the running tool call, with the text as that call's return;
    returns the file. The worker sets it per session; forks start from it."""
    decider: Callable[[str], Awaitable[Decider]] | None = None
    """The decision model of that name, for `decide` to ask and close; the worker sets it, and refuses one a private
    session may not send to."""
    spend: Callable[[float], None] | None = None
    """Add dollars a tool spent to the running turn's cost; the backend sets it."""
    plans_file: Path | None = None
    """The session's removal plans database (`aid.removals`); None keeps plans in memory, for tests."""
    _plans: PlanStore | None = None
    _lock: anyio.Lock = field(default_factory=anyio.Lock)

    def __post_init__(self) -> None:
        self.edits = EditSession(root=self.cwd)

    async def edit[T](self, work: Callable[[EditSession], T]) -> T:
        """pyedit is synchronous, and rope can be slow: one call at a time, off the event loop."""
        async with self._lock:
            return await anyio.to_thread.run_sync(work, self.edits)

    def diff(self, path: Path | None = None) -> str:
        """The staged diff, of one file (relative to the directory) or of all."""
        # pyedit names files by absolute path; the agent knows them by the session's directory.
        root = self.cwd.resolve()
        text = self.edits.diff_git().replace(f"a/{root}/", "a/").replace(f"b/{root}/", "b/")
        if path is None:
            return text
        sections = re.split(r"(?m)^(?=--- )", text)
        return "".join(s for s in sections if f"a/{path}\n" in s.split("\n+++", 1)[0] or f"+++ b/{path}\n" in s)

    async def plans(self) -> PlanStore:
        """The plans database, opened on the first removal."""
        if self._plans is None:
            self._plans = await PlanStore.open(self.plans_file or Path(":memory:"))
        return self._plans

    def confine(self, chdir: Path | None = None, writable: tuple[Path, ...] = ()) -> list[str]:
        """The argv prefix that puts a process the tools start in the sandbox; empty without one."""
        if self.sandbox is None:
            return []
        return bwrap_argv(
            self.sandbox,
            str(self.cwd),
            chdir=str(chdir) if chdir is not None else None,
            writable=[str(p) for p in writable],
        )

    def mode_for(self, tool_name: str) -> PermissionMode:
        if (mode := named_mode(self.overrides, tool_name)) is not None:
            return mode
        return self.mode if tool_name in self.asking else PermissionMode.ALLOW

    async def permit(
        self,
        tool_call_id: str,
        *,
        tool_name: str,
        title: str,
        input: JsonValue,
        remember: str | None = None,
        request_id: str | None = None,
    ) -> Verdict:
        """The session's answer. Hooks refuse first with the hook's message; in a waiting mode, a person's or
        the supervisor's: `remember` offers "always" for that key. `request_id` names the request, for a caller
        that recorded it before asking."""
        try:
            rendered = json.dumps(input, default=str)
        except TypeError, ValueError:
            rendered = str(input)
        if (hook := match_hook(list(self.hooks), tool_name, f"{title}\n{rendered}")) is not None:
            raise ModelRetry(hook.message)
        if not (mode := self.mode_for(tool_name)).waits:
            return Verdict(mode is PermissionMode.ALLOW)
        if remember is not None and remember in self.always:
            return Verdict(True)
        options = [PermissionChoice(option_id=YES, name="Yes", kind="allow_once")]
        if remember is not None:
            options.append(PermissionChoice(option_id=ALWAYS, name=f"Always allow {remember}", kind="allow_always"))
        options.append(PermissionChoice(option_id=NO, name="No", kind="reject_once"))
        request = PermissionRequest(
            request_id=request_id or uuid.uuid4().hex,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            title=title,
            input=input,
            options=options,
            mode=mode,
        )
        if self.emit is None:
            return Verdict(False)
        await self.emit(request)
        decision = PermissionDecision(request_id=request.request_id, option_id=NO, by=PermissionDecider.TIMEOUT)
        try:
            with anyio.move_on_after(self.timeout):
                decision = await self.waits.wait(request)
        except anyio.get_cancelled_exc_class():
            # Its asker is gone (a script past its time limit): settle the request, or its card stays open.
            with anyio.CancelScope(shield=True):
                await self.emit(
                    PermissionDecision(request_id=request.request_id, option_id=None, by=PermissionDecider.CANCEL)
                )
            raise
        await self.emit(decision)
        option_id = decision.option_id
        if option_id == ALWAYS and remember is not None:
            self.always.add(remember)
        said = None
        if decision.text:
            match decision.by:
                case PermissionDecider.SUPERVISOR:
                    speaker = "The supervisor"
                case PermissionDecider.PLUGIN:
                    speaker = f"aid's {decision.plugin or 'plugin'} check"
                case _:
                    speaker = "The person"
            said = f"{speaker} said: {decision.text}"
        return Verdict(option_id in (YES, ALWAYS), said)

    async def close(self) -> None:
        """Stop every running background task and the shell, reaping each. The worker is going: shielded, so
        a shutdown cancelling the close still leaves no process behind."""
        with anyio.CancelScope(shield=True):
            async with anyio.create_task_group() as tg:
                for task in self.tasks.values():
                    if not task.reaped:
                        if task.runner.returncode is None:
                            task.runner.cancel()
                        tg.start_soon(_reap, task)
                if self.shell is not None:
                    tg.start_soon(self.shell.aclose)
                    self.shell = None
                if self._plans is not None:
                    tg.start_soon(self._plans.aclose)
                    self._plans = None

    async def shell_run(self, command: str, time_limit: float) -> str:
        """Run `command` in the session's shell, starting it on first use, and report what it did."""
        first = self.shell is None
        if first:
            self.shell = ShellSession(cwd=self.cwd, store=self.store, argv=(*self.confine(), *SHELL_ARGV))
        assert self.shell is not None
        return _render_shell(await self.shell.run(command, time_limit=time_limit), time_limit, first)

    async def shell_restart(self) -> str:
        """Kill the session's shell now; the next `shell` call starts fresh. `cd` and env reset."""
        if self.shell is None:
            return "the shell never started; nothing to restart"
        await self.shell.restart()
        return "shell restarted; cd and env reset"

    async def watch(self, notify: Notifier) -> None:
        """The session's monitor loop, for the worker's life: each firing notifies the daemon, which wakes
        the session — a new turn when the loop is idle, the next one when a turn runs."""
        while True:
            await self.monitor_event.wait()
            # Fresh wait each round: anyio events fire once and never clear. Arrivals cannot slip past —
            # insertion happens before set with no checkpoint between, and firing reads the dict itself.
            self.monitor_event = anyio.Event()
            await self._watch_live(notify)

    async def _watch_live(self, notify: Notifier) -> None:
        """Poll watched monitors until none is left. Terminal tasks reap like task_output reaps them; each
        monitor judges what the poll saw, and a task's end retires its watches. Monitors armed mid-poll join
        the next round on their own. One failed send must not end the rest: each notification is isolated."""
        while self.monitors:
            for mid, monitor in list(self.monitors.items()):
                task = self.tasks.get(monitor.task_id)
                if task is None:
                    del self.monitors[mid]  # Never happens: tasks are never deleted. Drop it if it does.
                    continue
                await _enforce(task)
                if task.runner.returncode is not None and not task.reaped:
                    await _reap(task)
                lines = await self._new_lines(task, monitor) if monitor.condition.wants_output() else []
                view = WatchView(
                    ended=task.reaped,
                    exit_code=task.exit_code,
                    timed_out=task.timed_out,
                    stopped=task.stopped,
                    elapsed=(task.finished or task.started) - task.started,
                    age=anyio.current_time() - monitor.armed_at,
                    lines=lines,
                )
                firings, done = monitor.condition.evaluate(view)
                texts = [await _render_fire(task, monitor, firing) for firing in firings[:MATCH_FIRES_PER_POLL]]
                if len(firings) > MATCH_FIRES_PER_POLL:
                    texts.append(
                        f"Background task {task.id}: {len(firings) - MATCH_FIRES_PER_POLL} more matching "
                        f"lines this poll; refine the pattern, or read them with task_output {task.id}."
                    )
                for text in texts:
                    try:
                        await notify(monitor.task_id, text)
                    except Exception:
                        log.exception("notify_failed", monitor=mid, task=monitor.task_id)
                if done or task.reaped:
                    del self.monitors[mid]
            if self.monitors:
                await anyio.sleep(TASK_POLL)

    @staticmethod
    async def _new_lines(task: BackgroundTask, monitor: Monitor) -> list[Line]:
        """Output lines since the last poll, on the watched streams. Splits bytes on newlines first, so a
        multi-byte character split across polls still decodes; the last partial line waits for its newline."""
        files = {"stdout": task.stdout_file, "stderr": task.stderr_file}
        streams = [monitor.condition.stream] if monitor.condition.stream != "either" else ["stdout", "stderr"]
        lines: list[Line] = []
        for stream in streams:
            data, offset = await _read_new(files[stream], monitor.offsets.get(stream, 0))
            monitor.offsets[stream] = offset
            *complete, rest = (monitor.carries.get(stream, b"") + data).split(b"\n")
            monitor.carries[stream] = rest
            lines.extend(Line(stream, chunk.decode(errors="replace")) for chunk in complete)
        return lines

    def resolve(self, path: str) -> Path:
        """A path the agent names: under the session's directory, a pyrun record in the store, or a spilled
        tool result in the outputs directory."""
        if (record := _RECORD.match(path)) is not None:
            scope = self.store / record["scope"]
            return inside(scope / record["n"] if record["n"] else scope, record["file"])
        if Path(path).is_absolute():
            # Absolute is absolute: `inside` would read it as relative to the directory, and name a path there.
            target = Path(path).resolve()
            roots = (self.cwd.resolve(), self.store.resolve(), self.outputs.resolve())
            if not any(target.is_relative_to(root) for root in roots):
                raise AidError("outside", f"{path!r} is outside the session's directory")
            return target
        return inside(self.cwd, path)


CODING: ContextVar[Coding] = ContextVar("aid_coding")


def _coding() -> Coding:
    try:
        return CODING.get()
    except LookupError:
        raise AidError("no_coding", "aid's coding tools work only in an aid native session") from None


def _task(task_id: str) -> BackgroundTask:
    try:
        return _coding().tasks[task_id]
    except KeyError:
        raise AidError("unknown_task", f"no background task {task_id!r}; tasks lists them") from None


async def _read(path: Path) -> str:
    """A file's text, undecodable bytes replaced. The watch loop reads task output every poll, and a binary
    write must not end it — nor a tool's report."""
    try:
        data = await anyio.Path(path).read_bytes()
    except OSError:
        return ""
    return data.decode(errors="replace")


async def _read_new(path: Path, offset: int) -> tuple[bytes, int]:
    """Bytes of `path` past `offset`, and the new offset. A shrunk file reads from zero: record files only
    grow within a worker's life, so shrink means replace, and replace means start over. The offset advances
    only by what was read, so a file growing mid-read loses nothing."""
    try:
        size = (await anyio.Path(path).stat()).st_size
    except OSError:
        return b"", offset
    if size < offset:
        offset = 0
    if size == offset:
        return b"", offset
    try:
        async with await anyio.open_file(path, "rb") as file:
            await file.seek(offset)
            data = await file.read()
    except OSError:
        return b"", offset
    return data, offset + len(data)


async def _tail(path: Path, lines: int = TASK_TAIL) -> str:
    return "\n".join((await _read(path)).splitlines()[-lines:])


async def _reap(task: BackgroundTask) -> None:
    """Reap a finished task and record how it ended. Shielded: a cancelled turn must not orphan the
    bookkeeping while the process itself is already gone."""
    if task.reaped:
        return
    task.reaped = True
    with anyio.CancelScope(shield=True):
        try:
            await task.runner.__aexit__(None, None, None)
        except TimeoutError:
            task.timed_out = True
    task.finished = anyio.current_time()
    task.exit_code = task.runner.returncode


async def _enforce(task: BackgroundTask) -> None:
    """Kill a task past its deadline and reap it as timed out. The check runs wherever the agent touches
    the task, so an over-limit task is already dead by the time its output is read."""
    if task.runner.returncode is None and task.deadline is not None and anyio.current_time() >= task.deadline:
        task.runner.cancel()
        await _reap(task)
        task.timed_out = True


async def _report(task: BackgroundTask) -> str:
    """What the agent reads: running tasks a tail of their output so far, finished ones how they ended and
    all of their output (spilled past the limit by the tool wrapper)."""
    name = shlex.join(task.argv)
    if task.runner.returncode is None:
        tail = await _tail(task.stdout_file)
        return f"{task.id} is running (pid {task.runner.pid}): {name}\n{tail or '(no output yet)'}"
    elapsed = (task.finished or task.started) - task.started
    out = await _read(task.stdout_file)
    err = await _read(task.stderr_file)
    if task.timed_out:
        head = f"{task.id} timed out after {task.time_limit}s and was killed: {name}"
    elif task.stopped:
        head = f"{task.id} stopped (exit {task.exit_code}): {name}"
    else:
        head = f"{task.id} finished: exit {task.exit_code} after {elapsed:.1f}s: {name}"
    body = out or "(no output)"
    if err:
        body += f"\nstderr:\n{err}"
    return f"{head}\n{body}"


def _notify_head(task: BackgroundTask) -> str:
    """How a task ended, in one line. Terminal watches render this; wake turns carry it as written."""
    name = shlex.join(task.argv)
    elapsed = (task.finished or task.started) - task.started
    if task.timed_out:
        return f"Background task {task.id} timed out after {task.time_limit}s and was killed: {name}"
    if task.stopped:
        return f"Background task {task.id} stopped (exit {task.exit_code}): {name}"
    return f"Background task {task.id} finished: exit {task.exit_code} after {elapsed:.1f}s: {name}"


async def _notify_text(task: BackgroundTask) -> str:
    """A fired terminal watch's report: how the task ended, a tail of what it wrote, and where all of it
    lives. A wake turn carries this as its prompt, so it stays a head: the full output waits in
    task_output."""
    out = await _tail(task.stdout_file)
    err = await _tail(task.stderr_file)
    body = out or "(no output)"
    if err:
        body += f"\nstderr:\n{err}"
    return f"{_notify_head(task)}\n{body}\nRead all of its output with task_output {task.id}."


async def _render_fire(task: BackgroundTask, monitor: Monitor, firing: Firing) -> str:
    """One firing as the agent reads it: terminal kinds the end report, live kinds what fired and where the
    rest waits. Every rendering ends where the agent continues: task_output, or nothing left to hear."""
    if firing.kind in ("ended", "failed"):
        return await _notify_text(task)
    if firing.kind == "failed_moot":
        wants = f"exit {', '.join(map(str, monitor.condition.codes))}" if monitor.condition.codes else "failure"
        return f"{_notify_head(task)}\nThe watch asked for {wants} only."
    if firing.kind == "pattern":
        assert firing.line is not None
        line = firing.line.text
        clipped = (
            f"{line[:MATCH_LINE_LIMIT]}\n… {len(line) - MATCH_LINE_LIMIT} more characters"
            if len(line) > MATCH_LINE_LIMIT
            else line
        )
        return (
            f"Background task {task.id} matched {monitor.condition.pattern!r} on {firing.line.stream}:\n"
            f"{clipped}\nRead all of its output with task_output {task.id}."
        )
    tail = await _tail(task.stdout_file)
    return (
        f"Background task {task.id} still running {firing.age:.0f}s after arming: {shlex.join(task.argv)}\n"
        f"{tail or '(no output yet)'}\nRead all of its output with task_output {task.id}."
    )


def numbered(text: str, offset: int, limit: int) -> str:
    lines = text.splitlines()
    shown = lines[offset - 1 : offset - 1 + limit]
    body = "\n".join(f"{n:>6}\t{line}" for n, line in enumerate(shown, start=offset))
    rest = len(lines) - (offset - 1 + len(shown))
    return body + (f"\n… {rest} more lines; read with offset={offset + len(shown)}" if rest > 0 else "")


async def spill(text: str) -> str:
    """An oversize tool result as a stable head plus the file holding all of it. Content-addressed, so the
    same result always names the same path and the history never shifts under the prefix cache."""
    if len(text) <= SPILL_LIMIT:
        return text
    coding = _coding()
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    path = coding.outputs / f"{digest}.txt"
    await anyio.Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not await anyio.Path(path).exists():
        await anyio.Path(path).write_text(text)
    return f"{text[:SPILL_LIMIT]}\n… [full output in {path}; read it with read]"


async def ls(path: str = ".") -> str:
    """List a directory's entries, directories first with a trailing `/`: find your way before you read."""
    coding = _coding()
    target = coding.resolve(path)
    if not await anyio.Path(target).exists():
        raise AidError("no_such_file", f"{path} does not exist")
    if not await anyio.Path(target).is_dir():
        raise AidError("not_dir", f"{path} is a file; read it with read")
    entries = [(entry.name, await entry.is_dir()) async for entry in anyio.Path(target).iterdir()]
    entries.sort(key=lambda entry: (not entry[1], entry[0]))
    if not entries:
        return f"{path} is empty"
    return "\n".join(name + "/" if is_dir else name for name, is_dir in entries)


async def read(path: str, offset: int = 1, limit: int = READ_LIMIT) -> str | ToolAttachment:
    """Read a text file with line numbers, as it will be once your staged edits apply. A PNG, JPEG, GIF or WebP
    image or a PDF comes back as the file itself, where your model takes it.

    `path` is relative to your working directory. A `python` report's records read the same way: `3fa9c1.2/stdout`,
    `3fa9c1.2/stderr`, `3fa9c1/printed`. `offset` is the first line (1-based), `limit` how many."""
    coding = _coding()
    target = coding.resolve(path)
    if target.is_relative_to(coding.cwd.resolve()):
        content = await coding.edit(lambda s: s.read(target))
    else:
        content = await anyio.Path(target).read_bytes()
    if isinstance(content, str) and content.startswith("%PDF-"):
        # The staged view decodes what it can, and a PDF can be plain ASCII: it decoded losslessly, so this is exact.
        content = content.encode()
    if isinstance(content, bytes):
        if media_type(content) is not None:
            try:
                return ToolAttachment(content, f"{path}: {checked(content)}, {len(content)} bytes")
            except AidError as error:
                return f"{path} is a file the model cannot take: {error.message}"
        try:
            content = content.decode()
        except UnicodeDecodeError:
            return f"{path} is binary, {len(content)} bytes"
    return numbered(content, max(offset, 1), limit) or f"{path} is empty"


async def edit(path: str, old: str, new: str, replace_all: bool = False) -> str:
    """Replace `old` with `new` in a file, staged: nothing is written until apply_edits.

    `old` must match the file exactly, and occur once unless `replace_all`. Returns the file's staged diff."""
    coding = _coding()
    target = coding.resolve(path)

    def replace(session: EditSession) -> int:
        current = session.read(target)
        if isinstance(current, bytes):
            raise ValueError(f"{path} is binary")
        found = current.count(old)
        if found == 0:
            raise ValueError(f"{old!r} is not in {path}")
        if found > 1 and not replace_all:
            raise ValueError(f"{old!r} occurs {found} times in {path}: give more context, or replace_all=True")
        return session.edit(target, old, new)

    await coding.edit(replace)
    return coding.diff(target.relative_to(coding.cwd.resolve()))


async def write(path: str, content: str) -> str:
    """Create or replace a whole file, staged. Returns its staged diff."""
    coding = _coding()
    target = coding.resolve(path)
    await coding.edit(lambda s: s.write(target, content))
    return coding.diff(target.relative_to(coding.cwd.resolve()))


async def delete(path: str) -> str:
    """Delete a file, staged."""
    coding = _coding()
    target = coding.resolve(path)
    await coding.edit(lambda s: s.delete(target))
    return f"{path} will be deleted"


def _removal_text(preview: RemovalPreview) -> str:
    lines = [
        f"plan {preview.plan}: {preview.directories} directories and {preview.files} files ({preview.bytes} bytes)"
        + ("" if preview.tracked is None else f", {preview.tracked} tracked by git")
    ]
    lines += [f"  {entry}" for entry in preview.top]
    if preview.more:
        lines.append(f"  … {preview.more} more")
    if preview.kept:
        lines.append("kept:")
        lines += [f"  {entry}" for entry in preview.kept]
        if preview.kept_more:
            lines.append(f"  … {preview.kept_more} more")
    if preview.unmatched:
        lines.append(f"matched nothing: {', '.join(preview.unmatched)}")
    return "\n".join(lines)


async def remove(
    ctx: RunContext,
    paths: list[str] | None = None,
    globs: list[str] | None = None,
    regexes: list[str] | None = None,
    excludes: list[str] | None = None,
    kind: Literal["any", "file", "directory", "link"] = "any",
    older_than_days: float | None = None,
    untracked_only: bool = False,
    ignored_only: bool = False,
    preview: bool = False,
) -> str:
    """Delete files and directories in the session's directory, at once: nothing is staged. Use this, not `rm`.

    Plans first: the permission request carries the plan, and whoever answers can query every entry in it.
    - `paths`: exact paths. `globs`: `*`, `?`, `[…]`, `**` across directories, hidden names included, matched
      against the path relative to the session's directory (`build/**` takes build's contents, `build` itself
      stays). `regexes`: searched in that relative path. `.git` directories are never matched by a pattern.
    - A matched directory goes whole. `excludes` (globs) keep what they match and everything under it; a directory
      holding a kept entry stays, and the rest of it goes entry by entry.
    - `kind` limits what patterns match. `older_than_days`, `untracked_only`, `ignored_only` (git) keep files
      that fail them.
    - `preview`: plan and report, remove nothing, ask nobody. Use it to get patterns right first.
    A link is removed as a link. One file among staged edits: `delete` stages it."""
    coding = _coding()
    root = coding.cwd.resolve()
    removal = Removal(
        paths=paths or [],
        globs=globs or [],
        regexes=regexes or [],
        excludes=excludes or [],
        kind=kind,
        older_than_days=older_than_days,
        untracked_only=untracked_only,
        ignored_only=ignored_only,
    )
    git = await git_state(root)
    try:
        planned = await anyio.to_thread.run_sync(plan_removal, root, removal, git)
    except AidError as error:
        raise ModelRetry(error.message) from None
    if not planned.entries:
        return "nothing to remove" + (f"; matched nothing: {', '.join(planned.unmatched)}" if planned.unmatched else "")
    store = await coding.plans()
    request_id = None if preview else uuid.uuid4().hex
    plan_id = await store.record(removal, planned, ctx.tool_call_id or "", request_id)
    shown = removal_preview(plan_id, removal, planned)
    text = _removal_text(shown)
    if preview:
        return f"{text}\nnothing was removed (preview)"
    named = ", ".join(shown.top)
    verdict = await coding.permit(
        ctx.tool_call_id or "",
        tool_name="remove",
        title=f"remove plan {plan_id}: {shown.directories} directories, {shown.files} files: {named}"[:200],
        input=shown.model_dump(mode="json"),
        request_id=request_id,
    )
    if not verdict.allowed:
        await store.decide(plan_id, PlanStatus.REFUSED, verdict.said)
        return verdict.refusal("nothing was removed")
    await store.decide(plan_id, PlanStatus.REMOVED, verdict.said)
    outcomes = await anyio.to_thread.run_sync(execute_removal, root, planned.tops)
    await store.outcomes(plan_id, outcomes)
    lines = [f"removed plan {plan_id}: {shown.directories} directories, {shown.files} files"]
    lines += [f"  {path}: {outcome}" for path, outcome in outcomes.items() if outcome is not Outcome.REMOVED]
    return "\n".join(lines)


async def rename(old: str, new: str) -> str:
    """Move a file or a directory tree, staged."""
    coding = _coding()
    source, target = coding.resolve(old), coding.resolve(new)
    await coding.edit(lambda s: s.rename(source, target))
    return f"{old} will move to {new}"


async def rename_symbol(
    path: str, old_name: str, new_name: str, line: int | None = None, column: int | None = None
) -> str:
    """Rename a Python symbol everywhere it is used, imports included, staged. Without `line`/`column` the
    definition is found by `old_name`; an ambiguous name lists the candidates. Returns the staged diff."""
    coding = _coding()
    target = coding.resolve(path)
    await coding.edit(lambda s: s.rename_symbol(target, line=line, column=column, old_name=old_name, new_name=new_name))
    return coding.diff()


async def apply_patch(patch: str) -> str:
    """Stage a patch in OpenAI's apply_patch (V4A) format: `*** Begin Patch` … `*** End Patch`, with `*** Update
    File:`, `*** Add File:`, `*** Delete File:` and `*** Move to:` sections. Returns the staged diff."""
    coding = _coding()

    def stage(session: EditSession) -> None:
        session.apply_v4a(patch)  # pyright: ignore[reportUnknownMemberType] -- returns its operations, unused

    await coding.edit(stage)
    return coding.diff()


async def outline(path: str) -> str:
    """Every named definition in a file, with its lines: find your way in a file too big to read whole."""
    coding = _coding()
    target = coding.resolve(path)
    if await anyio.Path(target).is_dir():
        raise AidError("is_dir", f"{path} is a directory; outline reads a single file")
    nodes = await coding.edit(lambda s: s.outline(target))
    return "\n".join(f"{n.start_line}-{n.end_line}\t{n.kind}\t{n.name}" for n in nodes) or f"{path} defines nothing"


async def search(
    pattern: str, path: str = ".", glob: str | None = None, ignore_case: bool = False, limit: int = SEARCH_LIMIT
) -> str:
    """Find a regex (Python `re`, one line at a time) in the files under `path`, as `file:line: text`.

    `glob` keeps files whose path relative to your working directory matches it (`**/*.py`). Skipped: `.git`,
    paths a .gitignore excludes, binary files, files over 4 MiB and lines over 4000 characters. Stops at `limit`
    matches or after 30 seconds, and says so."""
    coding = _coding()
    try:
        regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as error:
        raise AidError("bad_pattern", f"{pattern!r}: {error}") from None
    start = coding.resolve(path)
    root = coding.cwd.resolve()
    hits, stopped = await coding.edit(lambda s: _search(s, root, start, regex, glob, max(limit, 1)))
    if not hits:
        return f"no match for {pattern!r} under {path}" + (f" ({stopped})" if stopped else "")
    return "\n".join(hits) + (f"\n… {stopped}; narrow path, glob or pattern" if stopped else "")


def _search(
    session: EditSession, root: Path, start: Path, regex: re.Pattern[str], glob: str | None, limit: int
) -> tuple[list[str], str | None]:
    deadline = time.monotonic() + SEARCH_SECONDS
    staged = session.staged()
    hits: list[str] = []
    for file in searched_files(session, start):
        if time.monotonic() > deadline:
            return hits, f"stopped after {SEARCH_SECONDS:g} seconds"
        shown = str(file.relative_to(root)) if file.is_relative_to(root) else str(file)
        if glob is not None and not PurePath(shown).full_match(glob):
            continue
        if (text := _searched_text(file, staged)) is None:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if len(line) <= SEARCH_LINE_CHARS and regex.search(line):
                hits.append(f"{shown}:{number}: {line[:SEARCH_SHOWN_CHARS]}")
                if len(hits) == limit:
                    return hits, f"stopped at {limit} matches"
    return hits, None


def searched_files(session: EditSession, start: Path) -> Iterator[Path]:
    if not start.is_dir():
        yield start
        return
    ignore = session.ignore_filter
    # .gitignore rules hold under the session's directory; a pyrun record or a spilled output has none.
    governed = start.is_relative_to(session.root)
    for directory, dirs, files in os.walk(start):
        here = Path(directory)
        dirs[:] = sorted(d for d in dirs if d != ".git" and not (governed and ignore.ignored(here / d, is_dir=True)))
        for name in sorted(files):
            if not (file := here / name).is_symlink() and not (governed and ignore.ignored(file)):
                yield file


def _searched_text(file: Path, staged: dict[Path, str | bytes | None]) -> str | None:
    """The file as `read` shows it: staged content first; None for a binary, oversized or vanished file."""
    if file in staged:
        content = staged[file]
    else:
        try:
            if file.stat().st_size > SEARCH_FILE_BYTES:
                return None
            content = file.read_bytes()
        except OSError:
            return None
    if content is None or isinstance(content, str):
        return content
    if b"\0" in content[:8192]:
        return None
    return content.decode(errors="replace")


async def show_edits() -> str:
    """Everything staged so far, as one diff."""
    return _coding().diff() or "nothing is staged"


async def compact(instructions: str) -> str:
    """Summarize the conversation so far into a digest focused by `instructions`, and replace older history
    with it: the digest plus recent turns is what later turns are sent. Call it when the context grows heavy,
    naming what the upcoming work needs. Returns the digest."""
    coding = _coding()
    if coding.compact is None:
        raise AidError("no_compact", "compaction needs an aid native session")
    return await coding.compact(instructions)


async def discard_edits() -> str:
    """Drop everything staged."""
    coding = _coding()
    coding.edits = EditSession(root=coding.cwd)
    return "staged edits dropped"


async def apply_edits(ctx: RunContext) -> str:
    """Write everything staged to disk. The session's permission mode decides; a person may be asked."""
    coding = _coding()
    # pyedit caches every file read among the staged ones; only the changed ones are edits.
    await coding.edit(lambda s: s.prune_unchanged())
    diff = coding.diff()
    if not diff:
        return "nothing is staged"
    files = sorted({coding.edits.relpath(p) for p in coding.edits.staged()})
    verdict = await coding.permit(
        ctx.tool_call_id or "",
        tool_name="apply_edits",
        title=f"write {len(files)} file{'s' if len(files) != 1 else ''}: {', '.join(files)}",
        input={"diff": clip(diff)},
    )
    if not verdict.allowed:
        return verdict.refusal("the edits stay staged")
    diffs = await coding.edit(_apply)
    coding.edits = EditSession(root=coding.cwd)
    if coding.emit is not None and diffs:
        await coding.emit(ToolCall(tool_call_id=ctx.tool_call_id, diffs=diffs))
    return f"wrote {', '.join(files)}"


def _apply(session: EditSession) -> list[ToolDiff]:
    """Write what is staged, and say what each text file held before and holds now. A deletion is new text ""."""
    diffs: list[ToolDiff] = []
    for path, new in session.staged().items():
        if isinstance(new, bytes):
            continue
        old: str | None = None
        if path.is_file():
            try:
                old = path.read_text()
            except UnicodeDecodeError:
                continue
        diffs.append(ToolDiff(path=session.relpath(path), old=old, new=new or ""))
    session.apply()  # pyright: ignore[reportUnknownMemberType] -- `paths` is unannotated
    return diffs


async def ask_user(
    ctx: RunContext, question: str, options: list[str] | None = None, recommended: str | None = None
) -> str:
    """Ask the person watching the session one question, and wait for their answer. `options` names the
    alternatives; empty asks open-ended. `recommended` names the option picked automatically when nobody
    answers in time; the answer then says it was picked for them. The answer names their pick, their own
    words, or both; when nobody answers in time with no recommendation, it says so, and you proceed with
    your best judgment."""
    coding = _coding()
    mode = coding.mode_for("ask_user")
    if mode is PermissionMode.DENY:
        raise AidError("questions_declined", "this session declines questions; proceed with your best judgment")
    names = options or []
    if recommended is not None and recommended not in names:
        raise AidError("unknown_option", f"{recommended!r} is not one of the options; name one of them")
    if not mode.waits or coding.emit is None:
        return "No one is watching; proceed with your best judgment."
    picked_id = str(names.index(recommended)) if recommended is not None else None
    request = PermissionRequest(
        request_id=uuid.uuid4().hex,
        tool_call_id=ctx.tool_call_id or "",
        tool_name="ask_user",
        title=question,
        options=[
            PermissionChoice(option_id=str(i), name=name, kind="ask_once", recommended=name == recommended)
            for i, name in enumerate(names)
        ],
        mode=mode,
    )
    await coding.emit(request)
    decision = PermissionDecision(request_id=request.request_id, option_id=None, by=PermissionDecider.TIMEOUT)
    # The recommendation fires first; a shorter session timeout refuses instead, with nobody to pick from.
    autoselect = picked_id is not None and coding.autoselect_after < coding.timeout
    with anyio.move_on_after(coding.autoselect_after if autoselect else coding.timeout):
        decision = await coding.waits.wait(request)
    if decision.by is PermissionDecider.TIMEOUT and autoselect:
        decision = PermissionDecision(request_id=request.request_id, option_id=picked_id, by=PermissionDecider.AUTO)
    await coding.emit(decision)
    picked = names[int(decision.option_id)] if decision.option_id is not None else None
    if decision.by is PermissionDecider.AUTO and picked is not None:
        return f'Nobody answered in time; proceeding with the recommended option "{picked}".'
    who = "The supervisor" if decision.by is PermissionDecider.SUPERVISOR else "The person"
    if picked is not None and decision.text:
        return f'{who} picked "{picked}" and added: {decision.text}'
    if picked is not None:
        return f'{who} picked "{picked}".'
    if decision.text:
        return f"{who} answered: {decision.text}"
    return "Nobody answered; proceed with your best judgment."


async def python(
    ctx: RunContext,
    script: str,
    time_limit: float = SCRIPT_TIME_LIMIT,
    mode: Literal["async", "sync", "xonsh", "in-loop"] = "async",
) -> str:
    """Run a Python script in your working directory, and report what it did.

    `async` runs an isolated async script through pyrun: top-level `await` works, and `run`, `cmd`, `sh`,
    `pyrun` and `Path` are in scope. There is no shell: argv only.

        r = await run("git", "status", "--short")      # r.text, r.lines, r.json(), r.code; non-zero raises Failed
        await run("grep", "x", "f", check=False)        # a non-zero exit is a result
        await run("make", cwd="sub", env={"CC": "clang"}, timeout=60, input="stdin text")
        r = await (cmd("rg", "-n", "TODO") | cmd("head", "-5"))    # pipefail
        async for line in cmd("pytest", "-x").lines(): ...          # stream
        a, b = await pyrun.all(cmd("make", "a"), cmd("make", "b"))  # together
        await sh("echo $HOME")                          # the one way to use a shell

    Each command asks the session's permission first; a refused one raises Denied. So does reading or writing a
    file outside your working directory; a refused access raises PermissionError. Everything a script starts
    dies when it ends or after `time_limit` seconds. Read a record's full output with read("<id>/stdout").

    `sync` runs an isolated plain script instead, for code with no `await` in it. `xonsh` runs the script
    as xonsh, the Python-powered shell: pipelines, globs and `!` subprocesses read shell-like, `@()` holds
    Python. `in-loop` runs the async script in the worker's own event loop: same scope as `async`, but no
    isolation. In-loop code shares the process, so it can inspect aid itself yet no gate can contain it; code
    that never awaits cannot be timed out, and then the worker needs a restart. The other modes ask per
    command; `sync`, `xonsh` and `in-loop` ask once for the whole script, which the person judges as written."""
    coding = _coding()
    tool_call_id = ctx.tool_call_id or ""
    if mode == "async":
        return await _python_async(coding, tool_call_id, script, time_limit) + await _unapplied(coding)
    if mode == "in-loop" and coding.sandbox is not None:
        raise AidError("sandboxed", "this session is sandboxed, and in-loop runs outside it; use async")
    verdict = await _permit_script(coding, tool_call_id, mode, script)
    if not verdict.allowed:
        return verdict.refusal("the script stays unrun")
    if mode == "sync":
        report = await _python_oneshot(coding, [sys.executable, "-c", script], mode, time_limit)
    elif mode == "xonsh":
        report = await _python_oneshot(coding, [sys.executable, "-m", "xonsh", "-c", script], mode, time_limit)
    else:
        report = await _python_in_loop(coding, script, time_limit)
    return report + await _unapplied(coding)


async def _unapplied(coding: Coding) -> str:
    """A note when edits wait staged: a script reads the disk, and agents test between staging and applying."""
    await coding.edit(lambda s: s.prune_unchanged())
    files = sorted({coding.edits.relpath(p) for p in coding.edits.staged()})
    if not files:
        return ""
    return f"\n[staged, not applied, so this run saw them as on disk: {', '.join(files)}; apply_edits writes them]"


async def _python_async(coding: Coding, tool_call_id: str, script: str, time_limit: float) -> str:
    # pyrun's gates answer yes or no: a script's refused command fails inside the script, which reports it.
    async def policy(command: Command) -> bool:
        verdict = await coding.permit(
            tool_call_id,
            tool_name="python",
            title=shlex.join(command.argv),
            input={"argv": list(command.argv), "cwd": command.cwd or "."},
            remember=Path(command.argv[0]).name,
        )
        return verdict.allowed

    async def files(access: FileAccess) -> bool:
        verdict = await coding.permit(
            tool_call_id,
            tool_name=PYTHON_READ if access.access == "read" else PYTHON_WRITE,
            title=f"{access.access} {access.path}",
            input={"path": access.path, "event": access.event},
        )
        return verdict.allowed

    report = await run_script(
        script,
        policy=policy,
        files=files,
        cwd=coding.cwd,
        store=coding.store,
        time_limit=time_limit,
        python=sys.executable,
        prefix=coding.confine(writable=(coding.store,)),
    )
    return report.render()


async def _permit_script(coding: Coding, tool_call_id: str, mode: str, script: str) -> Verdict:
    """One permit for the whole script: modes whose internals no gate can see are judged as written."""
    first = next((line for line in script.splitlines() if line.strip()), "(empty script)")
    return await coding.permit(
        tool_call_id,
        tool_name="python",
        title=f"{mode}: {first[:80]}",
        input={"mode": mode, "script": script},
    )


async def _python_oneshot(coding: Coding, argv: list[str], mode: str, time_limit: float) -> str:
    """Run argv once as a child and report exit, time and output. Awaited, so shellous's timeout is the
    same task that waits: it cancels no stranger."""
    started = anyio.current_time()
    try:
        full = [*coding.confine(), *argv]
        out = await sh(full[0], *full[1:]).set(cwd=str(coding.cwd), timeout=time_limit)
        code: int | None = 0
    except ResultError as error:
        out, code = error.result.output, error.result.exit_code
    except TimeoutError:
        return f"{mode} timed out after {time_limit}s."
    body = str(out) or "(no output)"
    return f"{mode} finished: exit {code} after {anyio.current_time() - started:.1f}s:\n{body}"


async def _python_in_loop(coding: Coding, script: str, time_limit: float) -> str:
    """Eval the script in the worker's loop, in pyrun's namespace and a scope of its own: the scope kills
    what the script leaves running, and records it under the session's store. Prints are caught; failures
    carry the script's own frames."""
    linecache.cache[SCRIPT_FILENAME] = (len(script), None, script.splitlines(keepends=True), SCRIPT_FILENAME)
    namespace: dict[str, Any] = {
        "__name__": "__main__",
        "run": pyrun.run,
        "cmd": pyrun.cmd,
        "sh": pyrun.sh,
        "pyrun": pyrun,
        "Path": Path,
    }
    code = compile(script, SCRIPT_FILENAME, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    printed = io.StringIO()
    started = anyio.current_time()
    failure: Exception | None = None
    finished = False
    scope = uuid.uuid4().hex[:6]
    with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
        async with Scope(id=f"loop-{scope}", store=coding.store, cwd=coding.cwd, policy=None):
            try:
                with anyio.move_on_after(time_limit):
                    outcome = eval(code, namespace)
                    if inspect.iscoroutine(outcome):
                        await outcome
                    finished = True
            except Exception as error:
                failure = error
    elapsed = anyio.current_time() - started
    body = printed.getvalue() or "(no output)"
    if failure is not None:
        return f"in-loop failed after {elapsed:.1f}s:\n{body}\nerror:\n{script_frames(failure)}"
    if not finished:
        return f"in-loop timed out after {time_limit}s:\n{body}"
    return f"in-loop finished after {elapsed:.1f}s:\n{body}"


def _render_shell(result: ShellResult, time_limit: float, first: bool) -> str:
    """A shell run as the agent reads it: how it ended, and whether the shell survived. A respawned shell
    says so up front, since the `cd` and env the agent built are gone."""
    body = result.output or "(no output)"
    reset = "the shell restarted fresh (cd and env reset), then: " if result.reset and not first else ""
    if result.timed_out:
        return f"{reset}shell timed out after {time_limit}s; the shell was killed, and the next command starts fresh:\n{body}"
    if result.code is None:
        return f"{reset}shell ended during the command; the next command starts fresh:\n{body}"
    return f"{reset}shell finished: exit {result.code} after {result.duration:.1f}s:\n{body}"


async def shell(ctx: RunContext, command: str, time_limit: float = SHELL_TIME_LIMIT) -> str:
    """Run a command in the session's shell, and report what it did. The shell persists: `cd` and exported
    variables stay for later calls, across turns. It starts in your working directory, without rc files.

    Each call asks the session's permission first, judged as written; there is no remembering, since every
    command differs. The command's stdin is empty, so anything interactive meets EOF. A timeout kills the
    shell, and the next call starts fresh and says the state reset; restart it yourself with shell_restart.
    Delete with the `remove` tool, not `rm`: its request shows exactly what goes."""
    coding = _coding()
    first_line = next((line for line in command.splitlines() if line.strip()), "(empty command)")
    verdict = await coding.permit(
        ctx.tool_call_id or "",
        tool_name="shell",
        title=first_line[:100],
        input={"command": command},
    )
    if not verdict.allowed:
        return verdict.refusal("the command stays unrun")
    return await coding.shell_run(command, time_limit)


async def shell_restart() -> str:
    """Restart the session's shell now: kill it and start fresh. `cd` and env reset. Runs nothing itself,
    so it asks no permission."""
    return await _coding().shell_restart()


async def background(
    ctx: RunContext,
    argv: list[str],
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    time_limit: float | None = None,
) -> str:
    """Start argv as a background task and return its id at once. The task outlives the turn: read its
    output with task_output, stop it with task_stop, list them with tasks. It dies with the worker, or
    sooner on its time limit, which kills it and reports the tail. argv only, no shell."""
    coding = _coding()
    if not argv:
        raise AidError("no_command", "background needs an argv, like python needs a script")
    directory = coding.cwd if cwd is None else inside(coding.cwd, cwd)
    verdict = await coding.permit(
        ctx.tool_call_id or "",
        tool_name="background",
        title=shlex.join(argv),
        input={"argv": [*argv], "cwd": cwd or "."},
        remember=Path(argv[0]).name,
    )
    if not verdict.allowed:
        return verdict.refusal("the task stays unstarted")
    coding.task_seq += 1
    task_id = f"bg{coding.task_seq}"
    task_dir = (coding.store / BACKGROUND_DIR / task_id).resolve()
    await anyio.Path(task_dir).mkdir(parents=True, exist_ok=True)
    full = [*coding.confine(directory), *argv]
    cmd = sh(full[0], *full[1:]).set(cwd=str(directory))
    if env:
        cmd = cmd.env(**env)
    runner = Runner(cmd.stdout(task_dir / "stdout").stderr(task_dir / "stderr"))
    await runner.__aenter__()
    coding.tasks[task_id] = BackgroundTask(
        id=task_id,
        argv=list(argv),
        runner=runner,
        stdout_file=task_dir / "stdout",
        stderr_file=task_dir / "stderr",
        time_limit=time_limit,
        deadline=anyio.current_time() + time_limit if time_limit is not None else None,
        started=anyio.current_time(),
    )
    return f"started {task_id}: {shlex.join(argv)} (pid {runner.pid})"


async def task_output(task_id: str, wait: float | None = None) -> str:
    """A background task's report: running tasks a tail of their output so far, finished ones how they
    ended and all of their output. `wait` polls up to that many seconds for a running task to finish."""
    task = _task(task_id)
    await _enforce(task)
    if task.runner.returncode is None and wait:
        with anyio.move_on_after(wait):
            while task.runner.returncode is None:
                await _enforce(task)
                await anyio.sleep(TASK_POLL)
    if task.runner.returncode is not None and not task.reaped:
        await _reap(task)
    return await _report(task)


async def task_stop(task_id: str) -> str:
    """Stop a background task: SIGTERM, then kill. Reports how it ended. Stopping a finished task reports
    its finish instead."""
    task = _task(task_id)
    await _enforce(task)
    if task.runner.returncode is None:
        task.stopped = True
        task.runner.cancel()
        await _reap(task)
    return await _report(task)


async def tasks() -> str:
    """The session's background tasks, running and finished, with how each ended."""
    coding = _coding()
    if not coding.tasks:
        return "no background tasks"
    lines: list[str] = []
    for task in coding.tasks.values():
        if task.runner.returncode is None:
            state = f"running (pid {task.runner.pid})"
        elif task.timed_out:
            state = "timed out"
        elif task.stopped:
            state = f"stopped (exit {task.exit_code})"
        else:
            state = f"finished (exit {task.exit_code})"
        lines.append(f"{task.id}: {shlex.join(task.argv)} — {state}")
    return "\n".join(lines)


async def monitor(
    ctx: RunContext,
    task_id: str,
    on: Literal["ended", "failed", "pattern", "running_after"] = "ended",
    pattern: str | None = None,
    stream: Literal["stdout", "stderr", "either"] = "either",
    after: float | None = None,
    codes: list[int] | None = None,
) -> str:
    """Watch a background task, and hear when the condition fires: a new turn when the loop is idle, the next
    turn when one runs. Watches live with their task and die with it; stop one early with monitor_stop.

    `on` names the condition: `ended` fires once at the task's end; `failed` fires once at an unclean end
    (timed out, stopped, or non-zero — or one of `codes`); `pattern` fires on every output line the `re`
    search matches, on `stream`; `running_after` fires once when the task is still running `after` seconds
    past arming. Each condition takes only its own parameters. Arming on a finished task still notifies: the
    watch fires on its next poll."""
    coding = _coding()
    task = _task(task_id)
    condition = Condition.parse(on, pattern, stream, after, codes)
    if armed := next(
        (
            mid
            for mid, monitor in coding.monitors.items()
            if monitor.task_id == task_id and monitor.condition == condition
        ),
        None,
    ):
        return f"{task_id} is already watched as {armed}"
    verdict = await coding.permit(
        ctx.tool_call_id or "",
        tool_name="monitor",
        title=f"watch {task_id} {condition.describe()}: {shlex.join(task.argv)}",
        input={
            "task_id": task_id,
            "on": on,
            "pattern": pattern,
            "stream": stream,
            "after": after,
            "codes": None if codes is None else [*codes],
        },
    )
    if not verdict.allowed:
        return verdict.refusal("nothing is watched")
    coding.monitor_seq += 1
    monitor_id = f"m{coding.monitor_seq}"
    coding.monitors[monitor_id] = Monitor(
        id=monitor_id, task_id=task_id, condition=condition, armed_at=anyio.current_time()
    )
    coding.monitor_event.set()
    return (
        f"watching {task_id} as {monitor_id}: {condition.describe()} starts a new turn when idle, "
        "or joins the next one when busy"
    )


async def monitor_stop(monitor_id: str) -> str:
    """Stop a watch early; the task runs on. Stopping what already fired, or never armed, says so."""
    coding = _coding()
    try:
        monitor = coding.monitors.pop(monitor_id)
    except KeyError:
        raise AidError("unknown_monitor", f"no watch {monitor_id!r}; monitors lists them") from None
    return f"stopped watching {monitor.task_id} as {monitor_id}"


async def monitors() -> str:
    """The session's watches, and what each fires on. Watches live with their task and die with it."""
    coding = _coding()
    if not coding.monitors:
        return "nothing is watched"
    lines: list[str] = []
    for monitor in coding.monitors.values():
        task = coding.tasks.get(monitor.task_id)
        argv = shlex.join(task.argv) if task is not None else "(task gone)"
        lines.append(f"{monitor.id}: {monitor.task_id} ({argv}) — {monitor.condition.describe()}")
    return "\n".join(lines)


def _sees_disk[**P](tool: Callable[P, Awaitable[str]]) -> Callable[P, Awaitable[str]]:
    """Programs read the disk, not the staging area. Measured 2026-10 on DeepSeek V4.1 Flash: an agent ran its
    tests without apply_edits, `read` showed its edits, and it concluded something reverted them."""

    @functools.wraps(tool)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> str:
        result = await tool(*args, **kwargs)
        coding = _coding()
        await coding.edit(lambda s: s.prune_unchanged())
        if not (staged := sorted({coding.edits.relpath(p) for p in coding.edits.staged()})):
            return result
        return f"[not applied: staged edits to {', '.join(staged)} are not on disk, so this ran without them]\n{result}"

    return wrapper


def retrying[**P, R](tool: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
    """A tool's failure goes back to the model as a retry with the reason: an exception would end the run.
    Oversize text results spill to a file, so no turn carries more than a head plus a path."""

    @functools.wraps(tool)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            result = await tool(*args, **kwargs)
        except ModelRetry:
            raise
        except Exception as error:
            reason = error.message if isinstance(error, AidError) else str(error)
            raise ModelRetry(f"{type(error).__name__}: {reason}") from error
        if isinstance(result, str):
            return cast(R, await spill(result))
        return result

    return wrapper


# Staging tools carry no write kind: nothing reaches disk until apply_edits, which reports its diffs.
coding_tools: Toolset = Toolset(
    [
        Tool(retrying(ls), kind="read"),
        Tool(retrying(read), kind="read"),
        retrying(edit),
        retrying(write),
        retrying(delete),
        Tool(retrying(remove), kind="delete", asks=True),
        retrying(rename),
        retrying(rename_symbol),
        retrying(apply_patch),
        Tool(retrying(outline), kind="read"),
        Tool(retrying(search), kind="read"),
        retrying(show_edits),
        retrying(discard_edits),
        retrying(compact),
        Tool(retrying(apply_edits), kind="edit", asks=True),
        Tool(retrying(ask_user), asks=True),
        Tool(retrying(_sees_disk(python)), kind="execute", asks=True, permissions=(PYTHON_READ, PYTHON_WRITE)),
        Tool(retrying(_sees_disk(shell)), kind="execute", asks=True),
        retrying(shell_restart),
        Tool(retrying(_sees_disk(background)), kind="execute", asks=True),
        retrying(task_output),
        retrying(task_stop),
        retrying(tasks),
        Tool(retrying(monitor), asks=True),
        retrying(monitor_stop),
        retrying(monitors),
    ],
)
