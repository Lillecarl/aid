from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from aid.protocol import AidError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import JsonValue

    from aid.protocol import (
        Activity,
        HistoryItem,
        Output,
        PaneAddress,
        PaneView,
        SessionEvent,
        SessionTool,
        Started,
    )
    from aid.spec import PermissionMode

type Emit = Callable[[SessionEvent], Awaitable[None]]
type Record = Callable[[str, HistoryItem], Awaitable[None]]
"""Records an entry of a turn nobody sent through aid, under the turn id the backend chose."""
type Report = Callable[[Activity], Awaitable[None]]
"""Tells the daemon what the agent is doing."""
type Notifier = Callable[[str, str], Awaitable[None]]
"""Tells the daemon a watch on one of the session's background tasks fired: its task id, and the report."""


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
class FollowingBackend(Backend, Protocol):
    """A backend whose agent also takes turns that do not come through aid.

    `runtime_checkable` matches by method name alone: keep `follow` unique among backends."""

    async def follow(self, record: Record, report: Report) -> None:
        """Runs for the worker's life, recording those turns. It returns when the agent has gone, which ends the
        worker."""
        ...


@runtime_checkable
class HookBackend(Backend, Protocol):
    """A backend whose agent calls aid from its hooks (`aid/hook.py`)."""

    async def hook(self, event: str, payload: JsonValue) -> JsonValue:
        """What the hook prints for the agent to act on; None for nothing."""
        ...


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
class PermissionBackend(Backend, Protocol):
    """A backend whose agent can wait on a person's answer to a PermissionRequest."""

    def answer_permission(
        self,
        request_id: str,
        option_id: str | None,
        plugin: str | None = None,
        text: str | None = None,
        supervisor: str | None = None,
    ) -> bool:
        """False when no such request waits, or the option is not one of its own. `plugin` names the plugin
        answering; None is a person. `supervisor` names the supervision link's supervisor answering; the
        daemon sets it, a worker never does. `text` is the answerer's own words; only a waiter that reads
        answer text (the `ask_user` tool) hands it to its agent."""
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
        left to watch, which ends nothing — unlike `follow`, whose return means the agent is gone."""


@runtime_checkable
class ScreenBackend(Backend, Protocol):
    """A backend with a terminal a person can look at."""

    async def screen(self, *, stylesheet: bool, since: int | None, wait: float) -> PaneView: ...

    def pane_address(self) -> PaneAddress: ...
