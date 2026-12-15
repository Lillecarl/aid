from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from aid.protocol import AidError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from aid.protocol import AnswerPermission, McpServers, Output, SessionEvent, SessionTool, Started
    from aid.spec import PermissionMode

type Emit = Callable[[SessionEvent], Awaitable[None]]
type Notifier = Callable[[str, str], Awaitable[None]]
"""Tells the daemon a watch on one of the session's background tasks fired: its task id, and the report."""
type TurnReader = Callable[[Emit], Awaitable[Output]]
"""Reads a turn the engine started by itself to its end, emitting its events as a prompt does."""
type Waker = Callable[[str | None, Callable[[], bool], TurnReader], Awaitable[None]]
"""Asks the worker to open a turn for one the engine started (what woke it, a claim, its reader): now, or once its
running turn ends. It opens the turn only if the claim, called just before, says True: a prompt may take it
first."""


class Backend(Protocol):
    """One agent session inside a worker. The worker runs at most one prompt at a time."""

    def started(self) -> Started:
        """What the backend knows about its agent once open; the worker sends it in Hello."""
        ...

    async def prompt(self, text: str, emit: Emit, attachments: Sequence[bytes] = ()) -> Output:
        """`attachments`: PNG, JPEG, GIF, WebP or PDF files that go with `text` (#66, #72). An engine that cannot send them
        refuses any (`refuse_attachments`)."""
        ...

    async def cancel(self) -> None: ...


def refuse_attachments(engine: str, attachments: Sequence[bytes]) -> None:
    if attachments:
        raise AidError("attachments_unsupported", f"{engine} sessions take no attachments yet")


@runtime_checkable
class CompactionBackend(Backend, Protocol):
    """A backend that summarizes its own history into a digest on request, and on its own when it fills up."""

    compacted: Callable[[str, str], Awaitable[None]] | None
    """Set by the worker: told of each compaction the backend chose (detail, digest)."""

    async def compact(self, instructions: str) -> str:
        """Replace older history with a digest focused by `instructions`; return the digest."""
        ...


@runtime_checkable
class SteerBackend(Backend, Protocol):
    """A backend whose engine takes messages into its running turn when the daemon hands them over (`Steer`)."""

    async def steer(self, text: str) -> bool:
        """Give the running turn `text`. True means the engine will act on it, in this turn or one the same prompt
        reads to its end; False means nothing was sent, and the messages wait for the turn's end."""
        ...


@runtime_checkable
class ModelBackend(Backend, Protocol):
    """A backend that changes its model live (`SetModel`), with no restart."""

    def set_model(self, model: str) -> None:
        """Run on `model` from the next turn on."""
        ...


@runtime_checkable
class PlanBackend(Backend, Protocol):
    """A backend whose engine plans before it acts on request (`SetPlan`)."""

    def set_plan(self, plan: bool) -> None:
        """Start each turn from the next on in plan mode, or not."""
        ...


@runtime_checkable
class RewindBackend(Backend, Protocol):
    """A backend whose engine goes back to the end of an earlier turn (`Rewind`)."""

    async def rewind(self, anchor: str) -> None:
        """Go on from `anchor`, that turn's `Output.anchor`, at the next turn."""
        ...


@runtime_checkable
class McpBackend(Backend, Protocol):
    """A backend whose engine reports its MCP servers and connects one again on request."""

    async def mcp_status(self) -> McpServers:
        """The servers as the engine has them now; never starts the engine to ask."""
        ...

    async def mcp_reconnect(self, server: str) -> None:
        """Connect `server` again; `AidError` when the engine cannot."""
        ...


@runtime_checkable
class ChannelBackend(Backend, Protocol):
    """A backend that hears channel MCP servers itself (native), and hands each message to the worker.

    `runtime_checkable` matches by method name alone: keep `channels` unique among backends."""

    async def channels(self, deliver: Callable[[str, str], Awaitable[None]]) -> None:
        """Runs for the worker's life, calling `deliver(server, text)` for each message a channel server pushes,
        those from before it started included."""
        ...


@runtime_checkable
class WakingBackend(Backend, Protocol):
    """A backend whose engine starts turns by itself, such as Claude Code when a background task ends."""

    woke: Waker | None
    """Set by the worker. Unset, an engine's own turn waits for the next prompt, which reads it."""


@runtime_checkable
class PermissionBackend(Backend, Protocol):
    """A backend whose agent can wait on a person's answer to a PermissionRequest."""

    def answer_permission(self, answer: AnswerPermission) -> bool:
        """False when no such request waits, or the option or answers do not fit it. `plugin` names the plugin
        answering, None a person; `supervisor` the supervision link's supervisor: the daemon sets both. `text`
        is the answerer's own words; only a waiter that reads answer text (the `ask_user` tool) hands it to its
        agent."""
        ...


@runtime_checkable
class ToolPolicyBackend(Backend, Protocol):
    """A backend that knows its agent's tools and answers permissions for each by name."""

    def session_tools(self) -> list[SessionTool]:
        """The agent's tools; the worker sends them in Hello."""
        ...

    def set_permissions(self, default: PermissionMode | None, tools: dict[str, PermissionMode | None]) -> None:
        """Apply `SetPermissions` to the next permit; a request already waiting keeps its own."""
        ...


@runtime_checkable
class WatchBackend(Backend, Protocol):
    """A backend whose session watches background tasks past their turn, notifying the daemon as watches fire.

    `runtime_checkable` matches by method name alone: keep `watch` unique among backends."""

    async def watch(self, notify: Notifier) -> None:
        """Runs for the worker's life, sending a notification per firing watch. It returns when nothing is
        left to watch, which ends nothing."""
