"""The daemon: owns sessions, starts workers, and routes requests and replies between clients and workers."""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import anyio
import anyio.to_thread
import structlog
import zmq
import zmq.asyncio
from pydantic import TypeAdapter, ValidationError

from aid import events, model_lists, plugin_host, plugins, sandbox, session_query, tenancy, zap
from aid.catalog import listing
from aid.client import spawn_plugin_client
from aid.control import AGENT_ID_PREFIX, authorize
from aid.history import HISTORY_FILE, HistoryLog, Recorder
from aid.inbox import INBOX_FILE, Inbox
from aid.launcher import CommandLauncher, WorkerArgs
from aid.messaging import AID_SENDER, BACKGROUND_SENDER, CHANNEL_SENDER, arrived, wake_prompt
from aid.paths import hook_socket
from aid.plugins import PLUGIN_FILE, Grant, PluginSpec
from aid.protocol import (
    WORK_TTL,
    Access,
    AcquireModelSlot,
    AddPlugin,
    AidError,
    AnswerDirectory,
    AnswerPermission,
    AppendNote,
    CallPlugin,
    CallResult,
    Cancel,
    ChangeDirectory,
    ChannelMessage,
    CloseWork,
    CompactSession,
    CreateSession,
    DeleteSession,
    DirectoryRequest,
    Done,
    Event,
    Failure,
    FindSessions,
    GetAccess,
    GetHistory,
    GetLive,
    GetMcpStatus,
    GetSpec,
    GetStatus,
    GetSummary,
    Hello,
    Invocation,
    Lifecycle,
    ListAgents,
    ListModels,
    ListModelSlots,
    ListPlugins,
    ListSessions,
    Live,
    LiveChunk,
    McpServers,
    MessageEntry,
    MessageHook,
    Note,
    Notify,
    Observed,
    OpenWork,
    Output,
    PermissionDecision,
    PermissionEvent,
    PermissionRequest,
    Principal,
    Prompt,
    PublishSupervision,
    ReceiveMessages,
    ReconnectMcp,
    ReleaseModelSlot,
    RemovePlugin,
    RequestDirectory,
    Rewind,
    SendMessage,
    ServeCalls,
    SessionInfo,
    SessionInfosAdapter,
    SessionStatus,
    SessionTool,
    SetAttention,
    SetHidden,
    SetModel,
    SetOwner,
    SetPermissions,
    SetPlan,
    SetSandbox,
    SetSupervisor,
    SetTags,
    Started,
    StartFailed,
    StartSession,
    Steer,
    StopSession,
    StreamChunk,
    TextDelta,
    ThoughtDelta,
    ToolCall,
    ToolEvent,
    ToolMode,
    ToolsReported,
    TurnEvent,
    Usage,
    WithdrawMessage,
    Woke,
    WorkOutput,
    answers_problem,
    decode_reply,
    decode_request,
    encode,
    request_id,
    to_json,
)
from aid.slots import ModelSlots
from aid.spec import (
    BUILTIN_MCP_SERVER,
    AcpSpec,
    AgentSpecAdapter,
    ClaudeSdkSpec,
    NativeSpec,
    PermissionMode,
    Sandbox,
    is_private,
    named_mode,
    tool_group,
)
from aid.summary import summarize
from aid_agent.attachments import refs

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping, Sequence

    from anyio.abc import TaskGroup, TaskStatus
    from anyio.streams.memory import MemoryObjectSendStream
    from pydantic import JsonValue

    from aid.client import Client
    from aid.launcher import Launcher, WorkerHandle
    from aid.paths import Paths
    from aid.plugins import Plugin
    from aid.protocol import Cost, HistoryEntry, HistoryItem, Request
    from aid.spec import AgentSpec

log = structlog.get_logger(__name__)

START_TIMEOUT: Final = 60.0
START_ERROR_GRACE: Final = 0.5
STOP_TIMEOUT: Final = 10.0
PLUGIN_CALL_TIMEOUT: Final = 30.0
"""Seconds a `CallPlugin` waits for the plugin's answer: a plugin gone mid-call never sends one."""
LIVE_LIMIT: Final = 65536
"""Characters of `usertee` output a session keeps for a page opened mid-command (`GetLive`)."""
OPEN_SESSIONS: Final = b"\0open " + events.SESSIONS
"""The key, never a topic, under which `_published` holds the list plugins without `private` get."""
SPEC_FILE: Final = "spec.json"
TOOLS_FILE: Final = "tools.json"
PRINCIPALS_FILE: Final = "principals.json"
SPEND_FILE: Final = "spend.json"
"""Each owner's spend, by calendar month: the record, since a deleted session takes its history along."""
_SPEND: Final = TypeAdapter(dict[str, dict[str, float]])
"""In the state dir: each person aid web relayed for, as last seen (`_saw`)."""
"""The tools the last worker reported, so a stopped session still lists them."""
WORK_CHECK: Final = 5.0
"""Seconds between looks for expired work turns."""
HIDDEN_FILE: Final = "hidden.txt"
"""The reason a session was hidden with (`SetHidden`); absent while it is shown."""
SessionToolsAdapter: Final = TypeAdapter(list[SessionTool])
# A spec holds env values and MCP headers, which are often credentials.
SESSION_DIR_MODE: Final = 0o700


@dataclass
class _Session:
    name: str
    spec: AgentSpec
    history: HistoryLog
    inbox: Inbox
    handle: WorkerHandle | None = None
    peer: bytes | None = None
    """The routing id of the worker's connection, from its Hello."""
    ready: anyio.Event = field(default_factory=anyio.Event)
    exited: anyio.Event = field(default_factory=anyio.Event)
    exit_code: int | None = None
    start_error: str | None = None
    start_failed: anyio.Event = field(default_factory=anyio.Event)
    lock: anyio.Lock = field(default_factory=anyio.Lock)
    turn: str | None = None
    """The prompt running now, a client's or a wake. The worker takes one at a time."""
    mail: anyio.Event = field(default_factory=anyio.Event)
    """Set when `inbox` gains a message, for a running native turn waiting on it (`ReceiveMessages`)."""
    steers: bool = False
    """The running worker's backend takes messages mid-turn by `Steer` (its Hello)."""
    sets_model: bool = False
    """The running worker's backend changes its model live (its Hello); else a `SetModel` restarts it."""
    dispatch: anyio.Lock = field(default_factory=anyio.Lock)
    """One inbox claim open at a time: a steer holds it until the worker answers, a wake until it sends."""
    started: Started | None = None
    """What the last worker said about its agent. Kept after it exits: the agent session carries on."""
    models: list[str] = field(default_factory=list[str])
    """What the latest turn's Usage named."""
    context: Usage | None = None
    """The latest of the agent's own Usage entries that measured its context."""
    cost: dict[str, float] = field(default_factory=dict[str, float])
    """Banked cost per currency: each closed agent session's last reported figure, as SessionSummary.cost."""
    latest: dict[str, float] = field(default_factory=dict[str, float])
    """The running agent session's latest cost per currency: folded into `cost` when the next session starts."""
    permissions: dict[str, PermissionRequest] = field(default_factory=dict[str, PermissionRequest])
    """Requests the agent waits on, by request id."""
    live: str = ""
    """The newest `usertee` output, at most LIVE_LIMIT characters, of the turn `live_turn`."""
    live_turn: str | None = None
    attention: str | None = None
    directory_request: DirectoryRequest | None = None
    tools: list[SessionTool] = field(default_factory=list[SessionTool])
    """What the last worker's Hello listed."""
    restart_pending: bool = False
    """A sandbox change waits for the running turn to end before the worker restarts under it."""
    spec_lock: anyio.Lock = field(default_factory=anyio.Lock)
    """Held from reading the spec to writing its change, so two changes never write over each other."""
    hidden: str | None = None
    """Why it was hidden (`SetHidden`), as `HIDDEN_FILE` holds it."""
    active_at: float = 0.0
    """When its history last grew."""
    work_until: float | None = None
    """While `turn` is a driver's work turn (`OpenWork`): when it expires unless renewed."""
    woke: str | None = None
    """A turn the engine started by itself (`Woke`) while `turn` was set: it becomes `turn` when that ends."""

    @property
    def running(self) -> bool:
        return self.handle is not None and self.ready.is_set() and not self.exited.is_set()

    def note(self, item: HistoryItem) -> None:
        """What a turn's entry changes in the status, whoever started the turn."""
        match item:
            case Usage(models=models, agent=None) if models or item.context_used is not None:
                if models:
                    self.models = models
                if item.context_used is not None:
                    self.context = item
            case PermissionRequest():
                self.permissions[item.request_id] = item
            case PermissionDecision():
                self.permissions.pop(item.request_id, None)
            case Started():
                self.started = item
                self.cost.update(self.latest)
                self.latest.clear()
            case _:
                pass
        # Apart from the match: every Usage counts toward cost, like SessionSummary.cost, whether or not it
        # named models.
        if isinstance(item, Usage) and item.session_cost is not None:
            self.latest[item.session_cost.currency] = item.session_cost.amount
        if isinstance(item, Usage) and item.cost is not None:
            self.cost[item.cost.currency] = self.cost.get(item.cost.currency, 0.0) + item.cost.amount

    def info(self) -> SessionInfo:
        return SessionInfo(
            name=self.name,
            kind=self.spec.kind,
            running=self.running,
            permissions=len(self.permissions),
            working=self.turn is not None,
            attention=self.attention,
            parent=self.spec.parent,
            supervisor=self.spec.supervisor,
            owner=self.spec.owner,
            private=is_private(self.spec),
            tags=self.spec.tags,
            hidden=self.hidden,
            # To the minute: the list republishes on each change, and history grows by the second.
            active_at=self.active_at // 60 * 60,
        )

    @property
    def busy(self) -> bool:
        return self.turn is not None

    def tool_modes(self) -> list[ToolMode]:
        """Each known tool's mode under the spec now, then the spec's settings for tools none reported. An unset
        Claude Code tool has none: Claude's own defaults decide it."""
        spec = self.spec

        def unset(tool: SessionTool) -> PermissionMode | None:
            match spec:
                case NativeSpec():
                    return spec.permission if tool.asks else PermissionMode.ALLOW
                case AcpSpec():
                    return spec.mode_for(tool.name)
                case _:
                    return None

        modes = [
            ToolMode(
                **tool.model_dump(),
                mode=named_mode(spec.tool_permissions, tool.name) or unset(tool),
                set=tool.name in spec.tool_permissions,
            )
            for tool in self.tools
        ]
        known = {tool.name for tool in self.tools}
        modes.extend(
            ToolMode(name=name, group="unreported", asks=False, mode=mode, set=True)
            for name, mode in spec.tool_permissions.items()
            if name not in known
        )
        return modes

    def status(self) -> SessionStatus:
        match self.spec:
            case AcpSpec():
                runs, servers = shlex.join(self.spec.command), [s.name for s in self.spec.mcp_servers]
            case NativeSpec():
                runs, servers = self.spec.runs, [s.name for s in self.spec.mcp_servers]
            case ClaudeSdkSpec():
                runs = shlex.join([*self.spec.command, "-p", "--model", self.spec.model])
                servers = [s.name for s in self.spec.mcp_servers]
        if self.spec.aid_tools and not isinstance(self.spec, NativeSpec):
            servers.append(BUILTIN_MCP_SERVER)
        return SessionStatus(
            name=self.name,
            kind=self.spec.kind,
            running=self.running,
            busy=self.turn is not None,
            pending=len(self.inbox),
            queued=self.inbox.queued(),
            pid=self.handle.pid if self.handle is not None and self.running else None,
            cwd=self.spec.cwd,
            runs=runs,
            mcp_servers=servers,
            aid_tools=self.spec.aid_tools,
            agent_session=self.started.agent_session if self.started else None,
            agent=self.started.agent if self.started else None,
            model=", ".join(self.models) or (self.started.model if self.started else None),
            permissions=list(self.permissions.values()),
            tools=self.tool_modes(),
            sandbox=self.spec.sandbox if isinstance(self.spec, NativeSpec) else None,
            plan=self.spec.plan if isinstance(self.spec, ClaudeSdkSpec) else None,
            permission=self.spec.permission,
            working=self.turn is not None,
            attention=self.attention,
            parent=self.spec.parent,
            supervisor=self.spec.supervisor,
            owner=self.spec.owner,
            private=is_private(self.spec),
            directory_request=self.directory_request,
            cost={**self.cost, **self.latest},
            context_used=self.context.context_used if self.context else None,
            context_size=self.context.context_size if self.context else None,
        )


def _named(request: Request) -> list[str]:
    """Every session `request` names: the one it acts on and those it links to."""
    session = getattr(request, "session", None)  # The ops naming one call it `session`.
    named: list[str | None] = [session if isinstance(session, str) else None]
    match request:
        case CreateSession():
            named += [request.spec.parent, request.spec.supervisor]
        case SendMessage():
            named += [request.to, request.sender]
        case SetSupervisor():
            named.append(request.supervisor)
        case PublishSupervision():
            named.append(request.event.session)
        case CallPlugin():
            argument = request.args.get("session")
            named += [request.caller, argument if isinstance(argument, str) else None]
        case _:
            pass
    return [name for name in named if name is not None]


def _month(at: float) -> str:
    return time.strftime("%Y-%m", time.gmtime(at))


async def write_whole(path: anyio.Path, data: bytes) -> None:
    """Write `path` whole or not at all: a reader (aid web, a restart after a crash) never sees half a file."""
    partial = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.partial")
    with anyio.CancelScope(shield=True):
        await partial.write_bytes(data)
        await partial.replace(path)


async def _resolved(spec: AgentSpec) -> AgentSpec:
    """`spec` with its cwd and writable paths resolved, so a link cannot carry them out of a role's roots."""
    cwd = str(await anyio.Path(spec.cwd).resolve())
    if not isinstance(spec, NativeSpec) or spec.sandbox is None:
        return spec.model_copy(update={"cwd": cwd})
    writable = [str(await anyio.Path(path).resolve()) for path in spec.sandbox.writable]
    return spec.model_copy(update={"cwd": cwd, "sandbox": spec.sandbox.model_copy(update={"writable": writable})})


def supervision_cycle(links: dict[str, str | None], name: str, supervisor: str) -> bool:
    """Whether pointing `name` at `supervisor` closes a cycle through the existing links: a later
    `SetSupervisor` could close one, and so could restored specs."""
    seen = {name}
    current: str | None = supervisor
    while current is not None and current not in seen:
        seen.add(current)
        current = links.get(current)
    return current is not None


class _Listener:
    """A ROUTER socket the daemon answers requests on, and the lock its sends take."""

    def __init__(self, sock: zmq.asyncio.Socket) -> None:
        self.sock = sock
        self._lock = anyio.Lock()

    async def send(self, peer: bytes, payload: bytes) -> None:
        async with self._lock:
            await self.sock.send_multipart([peer, payload])  # pyright: ignore[reportUnknownMemberType] -- pyzmq types msg_parts as a bare Sequence


@dataclass(frozen=True)
class _Peer:
    """Who sent a request: a connection on one of the daemon's ROUTER sockets."""

    listener: _Listener
    routing_id: bytes
    plugin: str | None = None
    """The plugin whose key the connection holds; None on the control socket."""
    agent_key: str | None = None
    principal: Principal | None = None
    """The person aid web relays for (aid#90): a frame before the request, taken on the control socket only."""

    async def send(self, payload: bytes) -> None:
        try:
            await self.listener.send(self.routing_id, payload)
        except zmq.ZMQError as error:
            # Agents connect to the workers socket, which is ROUTER_MANDATORY: one that left before its answer
            # (a deleted session's tool call mid long-poll) makes the send raise. The answer has no reader.
            if error.errno != zmq.EHOSTUNREACH:
                raise
            log.info("reply_undeliverable", agent_key=self.agent_key, plugin=self.plugin)


@dataclass
class _Waiter:
    """A request the daemon sent a worker itself and awaits: the worker's Done or Failure, or None if it exited."""

    session: str
    answered: anyio.Event = field(default_factory=anyio.Event)
    reply: Done | Failure | None = None


@dataclass(frozen=True)
class _Route:
    client: _Peer | None
    """None for a turn the daemon started itself, which only history sees."""
    session: str
    recorder: Recorder | None = None
    """Set for prompts: writes the turn to the session's history as it passes."""


class Daemon:
    def __init__(
        self,
        paths: Paths,
        launcher: Launcher,
        *,
        workers_listen: Sequence[str] = (),
        allow_worker_command: bool = False,
        plugin_dirs: Sequence[Path] | None = None,
        model_slots: Mapping[str, int] | None = None,
        stale_after: float = session_query.STALE_AFTER,
        policy: tenancy.Policy | None = None,
    ) -> None:
        """`policy`: roles and bindings for people aid web relays for (aid#90); None treats each as the operator.
        `workers_listen`: endpoints for workers besides `paths.workers`, such as `ws://` for remote ones.
        `allow_worker_command`: let sessions name their own worker command. It runs as the daemon with the
        session's worker credentials, so only allow it where session creators are trusted.
        `plugin_dirs`: where in-process plugins load from; None means the standard tiers
        (`aid.plugins.plugins_path`). Tests pass `[]` for no hosted plugins.
        `model_slots`: model hosts and how many requests each takes at once, across all sessions (`aid.slots`).
        `stale_after`: seconds a stopped session goes unused before lists hide it as stale."""
        self._paths = paths
        self._stale_after = stale_after
        self._policy = policy
        self._principals: dict[str, Principal] = {}
        """Each person as last seen, by user: their agents act with the groups they last logged in with."""
        self._spend: dict[str, dict[str, float]] = {}
        """USD by owner (lower case), then by month (`_month`)."""
        self._spend_lock = anyio.Lock()
        self._launcher = launcher
        self._workers_listen = list(workers_listen)
        self._allow_worker_command = allow_worker_command
        self._plugin_dirs = list(plugin_dirs) if plugin_dirs is not None else None
        self._slots = ModelSlots(model_slots or {})
        self._hosted: dict[str, anyio.CancelScope] = {}
        """Supervised plugin tasks running now, by name: removing the registration cancels the scope."""
        self._disabled_plugins: set[str] = set()
        self._autostarted: set[str] = set()
        """Plugins registered from their manifest's `autostart`, in memory only: each start registers them anew."""
        self._unwanted: set[str] = set()
        """Autostart plugins removed this daemon's lifetime: they stay off until added again."""
        """Plugins exhausting their restart budget stay disabled for this daemon's lifetime."""
        self._plugin_lock = anyio.Lock()
        self._sessions: dict[str, _Session] = {}
        self._routes: dict[str, _Route] = {}
        self._waiting: dict[str, _Waiter] = {}
        self._handling: set[str] = set()
        """Ids of requests still in `_dispatch`, which a route does not name yet."""
        self._ctx = zmq.asyncio.Context()
        self._clients = _Listener(self._ctx.socket(zmq.ROUTER))
        self._workers = self._ctx.socket(zmq.ROUTER)
        self._worker_clients = _Listener(self._workers)
        self._workers.setsockopt(zmq.ROUTER_MANDATORY, 1)
        self._keys = zap.Keys()
        zap.serve_curve(self._workers, self._keys)
        self._zap = self._ctx.socket(zmq.REP)
        self._events = self._ctx.socket(zmq.PUB)
        self._plugins = _Listener(self._ctx.socket(zmq.ROUTER))
        zap.serve_curve(self._plugins.sock, self._keys, zap.PLUGINS_DOMAIN)
        self._plugin_events = self._ctx.socket(zmq.PUB)
        zap.serve_curve(self._plugin_events, self._keys, zap.PLUGIN_EVENTS_DOMAIN)
        self._local_plugins = _Listener(self._ctx.socket(zmq.ROUTER))
        self._local_plugin_events = self._ctx.socket(zmq.PUB)
        """The same protocol over inproc, for tasks the daemon spawned: no CURVE, since no other process can
        connect, and the task's DEALER identity names the plugin."""
        self._plugin_private_events = self._ctx.socket(zmq.PUB)
        zap.serve_curve(self._plugin_private_events, self._keys, zap.PLUGIN_PRIVATE_EVENTS_DOMAIN)
        self._local_plugin_private_events = self._ctx.socket(zmq.PUB)
        """The plugin events of private sessions go only to these two, and so does the full session list."""
        self._events_lock = anyio.Lock()
        self._published: dict[bytes, bytes] = {}
        """The last status or list published per topic: publish only what changed."""
        self._tg: TaskGroup | None = None
        self._serving = False
        """True while the task group runs its loops: no wakes or firings during shutdown."""
        self._call_targets: dict[str, _Peer] = {}
        """The connection each plugin serves its calls on, from its latest `ServeCalls`."""
        self._hooks: dict[str, frozenset[str]] = {}
        """What each serving plugin hooks, from its latest `ServeCalls`."""
        self._calls: dict[str, tuple[str, MemoryObjectSendStream[CallResult]]] = {}
        """Calls waiting on a plugin's answer, by invocation id: the plugin and where its answer goes."""

    async def serve(self, *, task_status: TaskStatus[None] = anyio.TASK_STATUS_IGNORED) -> None:
        await anyio.Path(self._paths.runtime_dir).mkdir(mode=0o700, parents=True, exist_ok=True)
        await self._load_sessions()
        await self._load_plugins()
        await self._load_principals()
        await self._load_spend()
        await write_whole(anyio.Path(self._paths.server_key), self._keys.server.public.encode())
        self._published = self._state()  # As loaded: a reader's first fetch sees this, so it is no change.
        self._events.bind(self._paths.events)
        self._clients.sock.bind(self._paths.control)
        # Before the workers socket: libzmq accepts every CURVE client while no handler is bound.
        self._zap.bind(zap.ZAP_ENDPOINT)
        self._workers.bind(self._paths.workers)
        self._plugins.sock.bind(self._paths.plugins)
        self._plugin_events.bind(self._paths.plugin_events)
        self._local_plugins.sock.bind(plugins.INPROC_PLUGINS)
        self._local_plugin_events.bind(plugins.INPROC_PLUGIN_EVENTS)
        self._plugin_private_events.bind(self._paths.plugin_private_events)
        self._local_plugin_private_events.bind(plugins.INPROC_PLUGIN_PRIVATE_EVENTS)
        for endpoint in self._workers_listen:
            self._workers.bind(endpoint)
            log.info("listening", socket=endpoint)
        log.info("listening", socket=self._paths.control)
        try:
            async with anyio.create_task_group() as tg:
                self._tg = tg
                tg.start_soon(zap.handle, self._zap, self._keys)
                tg.start_soon(self._client_loop)
                tg.start_soon(self._worker_loop)
                tg.start_soon(self._plugin_loop)
                tg.start_soon(self._plugin_loop, self._local_plugins, True)
                tg.start_soon(self._expire_work)
                task_status.started()
                self._serving = True
                for session in self._sessions.values():
                    if session.inbox:
                        tg.start_soon(self._wake, session)
                tg.start_soon(self._reconcile_plugins)
                try:
                    await anyio.sleep_forever()
                finally:
                    # Inside the task group: its shielded watchers must see the workers exit before it can close.
                    self._serving = False
                    with anyio.CancelScope(shield=True):
                        await self._stop_all()
        finally:
            self._clients.sock.close(linger=0)
            self._workers.close(linger=0)
            self._zap.close(linger=0)
            self._events.close(linger=0)
            self._plugins.sock.close(linger=0)
            self._plugin_events.close(linger=0)
            self._local_plugins.sock.close(linger=0)
            self._local_plugin_events.close(linger=0)
            self._plugin_private_events.close(linger=0)
            self._local_plugin_private_events.close(linger=0)
            self._ctx.term()

    async def _load_sessions(self) -> None:
        sessions_dir = anyio.Path(self._paths.state_dir) / "sessions"
        if not await sessions_dir.exists():
            return
        on_disk: set[str] = set()
        async for session_dir in sessions_dir.iterdir():
            spec_file = session_dir / SPEC_FILE
            if not await spec_file.exists():
                continue
            on_disk.add(session_dir.name)
            await session_dir.chmod(SESSION_DIR_MODE)
            stored = await spec_file.read_bytes()
            try:
                spec = AgentSpecAdapter.validate_json(stored)
            except ValidationError:
                log.exception("invalid_session_spec", session=session_dir.name)
                continue
            # The model reads older files (its validators upgrade them); the file then holds what it reads as.
            if (current := AgentSpecAdapter.dump_json(spec)) != stored:
                await write_whole(spec_file, current)
                log.info("session_spec_rewritten", session=session_dir.name)
            session = self._new_session(session_dir.name, spec)
            if await (tools_file := session_dir / TOOLS_FILE).exists():
                try:
                    session.tools = SessionToolsAdapter.validate_json(await tools_file.read_bytes())
                except ValidationError:
                    log.warning("invalid_session_tools", session=session_dir.name)
            if await (hidden_file := session_dir / HIDDEN_FILE).exists():
                session.hidden = (await hidden_file.read_text()).strip() or None
            history_file = session_dir / HISTORY_FILE
            session.active_at = (await (history_file if await history_file.exists() else spec_file).stat()).st_mtime
            session.attention = await session.inbox.restore()
            if session.inbox:
                session.mail.set()
            self._sessions[session_dir.name] = session
        log.info("sessions_restored", count=len(self._sessions))
        for session in self._sessions.values():
            try:
                self._check_supervisor(session.name, session.spec)
            except AidError as error:
                log.warning("invalid_supervision_link", session=session.name, error=error.message)
                session.spec = session.spec.model_copy(update={"supervisor": None})
        # A delete that stopped partway leaves children. A parent whose spec failed to load is kept with its children.
        while orphans := [s for s in self._sessions.values() if s.spec.parent and s.spec.parent not in on_disk]:
            for orphan in orphans:
                log.info("orphan_deleted", session=orphan.name, parent=orphan.spec.parent)
                on_disk.discard(orphan.name)
                await self._delete(orphan)

    async def _load_principals(self) -> None:
        try:
            known = await anyio.Path(self._paths.state_dir / PRINCIPALS_FILE).read_bytes()
            self._principals = {p.user: p for p in TypeAdapter(list[Principal]).validate_json(known)}
        except FileNotFoundError:
            return
        except (OSError, ValidationError) as error:
            log.warning("principals_unreadable", error=str(error))

    async def _load_spend(self) -> None:
        try:
            self._spend = _SPEND.validate_json(await anyio.Path(self._paths.state_dir / SPEND_FILE).read_bytes())
        except FileNotFoundError:
            return
        except (OSError, ValidationError) as error:
            log.warning("spend_unreadable", error=str(error))

    async def _count_spend(self, owner: str, cost: Cost, at: float) -> None:
        if cost.currency != "USD":
            log.warning("spend_not_counted", owner=owner, currency=cost.currency)
            return
        async with self._spend_lock:
            months = self._spend.setdefault(owner.lower(), {})
            month = _month(at)
            months[month] = months.get(month, 0.0) + cost.amount
            try:
                await write_whole(anyio.Path(self._paths.state_dir / SPEND_FILE), _SPEND.dump_json(self._spend))
            except OSError:
                log.exception("spend_write_failed")

    def _with_spend(self, held: Access) -> Access:
        if held.user is None:
            return held
        spent = self._spend.get(held.user.lower(), {}).get(_month(time.time()), 0.0)
        return held.model_copy(update={"spent": spent})

    def _over_budget(self, session: _Session) -> str | None:
        """Why `session` may start no turn: its owner's month is spent. Ownerless sessions are the operator's."""
        owner = session.spec.owner
        if owner is None or self._policy is None:
            return None
        principal = self._principals.get(owner, Principal(user=owner))
        return tenancy.over_budget(self._with_spend(tenancy.access(self._policy, principal)))

    async def _load_plugins(self) -> None:
        plugins_dir = anyio.Path(self._paths.state_dir) / "plugins"
        if not await plugins_dir.exists():
            return
        async for plugin_dir in plugins_dir.iterdir():
            spec_file = plugin_dir / PLUGIN_FILE
            if not await spec_file.exists():
                continue
            try:
                spec = PluginSpec.model_validate_json(await spec_file.read_bytes())
            except ValidationError:
                log.exception("invalid_plugin_spec", plugin=plugin_dir.name)
                continue
            self._keys.plugins[spec.name] = spec
        log.info("plugins_registered", count=len(self._keys.plugins))

    async def _stop_all(self) -> None:
        async with anyio.create_task_group() as tg:
            for session in self._sessions.values():
                tg.start_soon(self._stop, session)

    async def _publish(self, topic: bytes, payload: bytes) -> None:
        """To the operator and `private` plugins; to other plugins only an open session's topic. A session no longer
        known counts as private, and the list goes to them by `_publish_open`."""
        name = events.topic_session(topic)
        open_topic = name is not None and name in self._sessions and not self._private(name)
        async with self._events_lock:
            for sock in (self._events, self._plugin_private_events, self._local_plugin_private_events):
                await sock.send_multipart([topic, payload])  # pyright: ignore[reportUnknownMemberType] -- pyzmq types msg_parts as a bare Sequence
            if open_topic:
                await self._publish_open_locked(topic, payload)

    async def _publish_open(self, topic: bytes, payload: bytes) -> None:
        """To plugins without `private` only."""
        async with self._events_lock:
            await self._publish_open_locked(topic, payload)

    async def _publish_open_locked(self, topic: bytes, payload: bytes) -> None:
        for sock in (self._plugin_events, self._local_plugin_events):
            await sock.send_multipart([topic, payload])  # pyright: ignore[reportUnknownMemberType] -- pyzmq types msg_parts as a bare Sequence

    def _state(self) -> dict[bytes, bytes]:
        """Each status by its topic, the list, and under `OPEN_SESSIONS` the list without private sessions."""
        current = {events.status_topic(s.name): s.status().model_dump_json().encode() for s in self._sessions.values()}
        current[events.SESSIONS] = SessionInfosAdapter.dump_json(self._infos(cleared=True))
        current[OPEN_SESSIONS] = SessionInfosAdapter.dump_json(self._infos(cleared=False))
        return current

    def _infos(self, *, cleared: bool, held: Access | None = None) -> list[SessionInfo]:
        """The sessions a viewer sees, most recently active first, each with why lists hide it. Derived over the
        viewer's own set: a count of hidden ones must not leak the private ones, nor other tenants'."""
        infos = [
            s.info()
            for s in self._sessions.values()
            if (cleared or not is_private(s.spec)) and (held is None or tenancy.sees(held, s.spec.owner))
        ]
        annotated = session_query.annotate(infos, now=time.time(), stale_after=self._stale_after)
        return session_query.ordered(annotated)

    async def _publish_changes(self) -> None:
        """Publish each status and the list if it differs from what was published last."""
        current = self._state()
        for topic, payload in current.items():
            if self._published.get(topic) != payload:
                self._published[topic] = payload
                if topic == OPEN_SESSIONS:
                    await self._publish_open(events.SESSIONS, payload)
                else:
                    await self._publish(topic, payload)
        for gone in self._published.keys() - current.keys():
            del self._published[gone]

    async def _publish_entry(self, name: str, entry: HistoryEntry) -> None:
        await self._publish(events.history_topic(name), entry.model_dump_json().encode())

    async def _send_worker(self, session: _Session, request: Request) -> None:
        peer = session.peer
        if peer is None:
            raise zmq.ZMQError(zmq.EHOSTUNREACH, f"no worker connected for {session.name!r}")
        await self._worker_clients.send(peer, encode(request))

    async def _client_loop(self) -> None:
        if self._tg is None:
            raise RuntimeError("daemon is not serving")
        while True:
            frames = await self._clients.sock.recv_multipart()
            client = _Peer(self._clients, frames[0])
            # A DEALER's request is one frame, or a principal and the request; anything else would end this loop.
            if len(frames) not in (2, 3):
                await client.send(encode(Failure(id="", code="invalid_request", message="a request is one frame")))
                continue
            try:
                if len(frames) == 3:
                    client = _Peer(self._clients, frames[0], principal=Principal.model_validate_json(frames[1]))
                request = decode_request(frames[-1])
            except ValidationError as error:
                failure = Failure(id=request_id(frames[-1]), code="invalid_request", message=str(error))
                await client.send(encode(failure))
                continue
            if client.principal is not None:
                await self._saw(client.principal)
            self._tg.start_soon(self._handle, client, request)

    @contextlib.asynccontextmanager
    async def plugin_client(self, name: str) -> AsyncGenerator[Client]:
        """A plugin client for a task spawned as `name`: inproc sockets on this daemon's context, which inproc
        peers must share, with the task's name as its identity. It follows the events its registration allows."""
        async with spawn_plugin_client(self._ctx, name, private=self._plugin_private(name)) as client:
            yield client

    async def _reconcile_plugins(self) -> None:
        """Start supervised tasks for hosted plugins missing one, and stop tasks whose plugin left the registry
        or lost the grants its code declares. Runs at startup and after every registry change."""
        async with self._plugin_lock:
            await self._reconcile_plugins_locked()

    async def _reconcile_plugins_locked(self) -> None:
        if self._tg is None:
            raise RuntimeError("daemon is not serving")
        try:
            catalog = await plugin_host.hosted(self._plugin_dirs)
        except (AidError, TimeoutError) as error:
            # Running tasks keep running: a failed listing says nothing about them.
            log.error("plugin_catalog_failed", error=f"{type(error).__name__}: {error}")
            return
        for problem in catalog.problems:
            log.warning("plugin_problem", problem=problem)
        for name, reason in catalog.declined.items():
            log.info("plugin_declined", plugin=name, reason=reason)
        for name, spec in plugin_host.autostart(catalog).items():
            if name not in self._keys.plugins and name not in self._unwanted:
                self._keys.plugins[name] = spec
                self._autostarted.add(name)
        wanted = dict(plugin_host.enabled(catalog, self._keys.plugins))
        for name in self._hosted.keys() - wanted.keys():
            log.info("plugin_stopped", plugin=name)
            self._hosted.pop(name).cancel()
        for name, cls in wanted.items():
            if name not in self._hosted and name not in self._disabled_plugins:
                try:
                    plugin = cls()
                except Exception as error:
                    log.warning("plugin_not_instantiated", plugin=name, error=f"{type(error).__name__}: {error}")
                    continue
                scope = anyio.CancelScope()
                self._hosted[name] = scope
                self._tg.start_soon(self._host_one, name, plugin, scope)

    async def _host_one(self, name: str, plugin: Plugin, scope: anyio.CancelScope) -> None:
        """Supervise one plugin task under `scope`, which removing the registration cancels."""
        log.info("plugin_started", plugin=name)
        with scope:
            try:
                await plugin_host.supervise(self._ctx, name, plugin)
                if self._hosted.get(name) is scope:
                    self._disabled_plugins.add(name)
            finally:
                # Removal/re-registration can install a replacement before this cancelled task unwinds.
                if self._hosted.get(name) is scope:
                    self._hosted.pop(name, None)

    async def _plugin_loop(self, listener: _Listener | None = None, local: bool = False) -> None:
        """Requests from plugins: each checked against the grants its plugin holds now. `local` reads the name
        from the connection's routing id — the DEALER identity the daemon set where it spawned the task, which
        no other process can hold, since inproc peers are process-private. Anything else proves its name with
        its key, through the ZAP handler's User-Id."""
        if self._tg is None:
            raise RuntimeError("daemon is not serving")
        listener = self._plugins if listener is None else listener
        while True:
            frames = await listener.sock.recv_multipart(copy=False)
            if local:
                try:
                    name = frames[0].bytes.decode("ascii")
                except UnicodeDecodeError as error:
                    raise TypeError(f"routing id is {frames[0].bytes!r}") from error
            else:
                # The plugin the ZAP handler named for this connection's key.
                name = frames[-1].get("User-Id")  # pyright: ignore[reportArgumentType] -- pyzmq's stub knows only the int options; libzmq also takes metadata names  # pyrefly: ignore[bad-argument-type]
                if not isinstance(name, str):
                    raise TypeError(f"User-Id is {name!r}")
            client = _Peer(listener, frames[0].bytes, plugin=name)
            if len(frames) != 2:
                await client.send(encode(Failure(id="", code="invalid_request", message="a request is one frame")))
                continue
            try:
                request = decode_request(frames[1].bytes)
            except ValidationError as error:
                failure = Failure(id=request_id(frames[1].bytes), code="invalid_request", message=str(error))
                await client.send(encode(failure))
                continue
            spec = self._keys.plugins.get(name)
            if spec is None or not spec.allows(request.op):
                message = f"plugin {name!r} may not send {request.op!r}"
                await client.send(encode(Failure(id=request.id, code="forbidden", message=message)))
                continue
            if isinstance(request, SendMessage) and Grant.SUPERVISE not in spec.grants:
                request = request.model_copy(update={"sender": plugins.sender(name), "usage": None})
            elif isinstance(request, SendMessage) and not request.sender:
                request = request.model_copy(update={"sender": plugins.sender(name)})
            self._tg.start_soon(self._handle, client, request)

    async def _handle(self, client: _Peer, request: Request) -> None:
        try:
            # Replies route by request id, whichever client sent it: a second request under an id in flight would
            # take the first one's replies.
            if request.id in self._routes or request.id in self._handling:
                raise AidError("duplicate_id", f"a request {request.id!r} is in flight")
            self._handling.add(request.id)
            try:
                reply = await self._dispatch(client, request)
            finally:
                self._handling.discard(request.id)
        except AidError as error:
            reply = Failure(id=request.id, code=error.code, message=error.message)
        except Exception as error:
            log.exception("request_failed", id=request.id)
            reply = Failure(id=request.id, code="internal", message=f"{type(error).__name__}: {error}")
        if reply is not None:
            await client.send(encode(reply))
        await self._publish_changes()

    async def _dispatch(self, client: _Peer, request: Request) -> Done | None:
        actor: str | None = None
        if client.agent_key is not None:
            actor = self._keys.agent_session(client.agent_key)
            if actor is None:
                raise AidError("unauthenticated", "agent control credentials were revoked")
            request = authorize(request, actor)
        held = self._access(client, actor)
        if not held.unrestricted:
            self._tenant_check(held, request, actor, person=client.principal is not None)
        tenant = None if held.unrestricted else held
        cleared = self._cleared(client)
        if not cleared:
            self._hide_private(request)
        match request:
            case CreateSession():
                await self._create(request, client)
                return Done(id=request.id, data={"name": request.name})
            case GetAccess():
                return Done(id=request.id, data=held.model_dump(mode="json"))
            case ListSessions():
                infos = self._infos(cleared=cleared, held=tenant)
                return Done(id=request.id, data=[info.model_dump(mode="json") for info in infos])
            case FindSessions():
                try:
                    page = session_query.find(
                        self._infos(cleared=cleared, held=tenant),
                        request.query,
                        limit=request.limit,
                        after=request.after,
                    )
                except ValueError as error:
                    raise AidError("bad_query", str(error)) from None
                return Done(id=request.id, data=page.model_dump(mode="json"))
            case SetHidden():
                await self._set_hidden(self._session(request.session), request.reason)
                return Done(id=request.id)
            case OpenWork():
                session = self._session(request.session)
                if session.turn is not None:
                    raise AidError("busy", f"{session.name!r} is in a turn")
                turn = uuid.uuid4().hex
                session.turn, session.work_until = turn, time.monotonic() + WORK_TTL
                await self._live(session, f"{request.title}\n")
                await self._publish_turn(session.name, turn, "started", "work")
                return Done(id=request.id, data={"turn": turn})
            case WorkOutput():
                session = self._work(request.session, request.turn)
                session.work_until = time.monotonic() + WORK_TTL
                if request.text:
                    await self._live(session, request.text)
                return Done(id=request.id)
            case CloseWork():
                session = self._work(request.session, request.turn)
                session.work_until = None
                await self._end_turn(session.name, request.turn, "done")
                return Done(id=request.id)
            case ListAgents():
                return Done(id=request.id, data=(await listing()).model_dump(mode="json"))
            case ListModels():
                models = await model_lists.listing(request.provider)
                return Done(id=request.id, data=models.model_dump(mode="json"))
            case Prompt():
                # Before the lookup: from it to `session.turn` nothing may await, or a delete slips in between.
                attachments = await anyio.to_thread.run_sync(refs, request.attachments) if request.attachments else []
                session = self._session(request.session)
                if session.turn is not None:
                    raise AidError("busy", f"{session.name!r} is in a turn")
                if (spent := self._over_budget(session)) is not None:
                    raise AidError("budget_spent", spent)
                session.turn = request.id
                try:
                    await self._set_hidden(session, None)
                    await self._ensure_running(session)
                    recorder = Recorder(session.history, request.id)
                    await recorder.prompt(request.text, attachments)
                    self._routes[request.id] = _Route(client, session.name, recorder)
                    await self._send_worker(session, request)
                    await self._publish_turn(session.name, request.id, "started", "prompt")
                except BaseException:
                    self._routes.pop(request.id, None)
                    session.turn = None
                    raise
                return None
            case GetStatus():
                return Done(id=request.id, data=self._session(request.session).status().model_dump(mode="json"))
            case SendMessage():
                await self._send_message(request)
                return Done(id=request.id)
            case ReceiveMessages():
                session = self._session(request.session)
                # Outside a turn the inbox wakes a turn of its own; inside one, the turn may take them between steps.
                if session.turn is None:
                    raise AidError("not_in_turn", f"{session.name!r} takes its messages as turns: none is running")
                with anyio.move_on_after(request.wait):
                    while not session.inbox.ready(interrupts_only=session.busy):
                        mail = session.mail
                        await mail.wait()
                        if session.mail is mail:
                            session.mail = anyio.Event()
                if client.agent_key is not None and self._keys.agent_session(client.agent_key) != session.name:
                    raise AidError("unauthenticated", "agent control credentials were revoked")
                taken = await session.inbox.claim(request.id, interrupts_only=session.busy)
                await session.inbox.finish(request.id)
                session.mail = anyio.Event()
                if session.inbox:
                    session.mail.set()
                return Done(id=request.id, data=[m.model_dump(mode="json") for m in taken])
            case Cancel():
                session = self._session(request.session)
                if not session.running:
                    return Done(id=request.id)
                self._routes[request.id] = _Route(client, session.name)
                await self._send_worker(session, request)
                return None
            case CompactSession():
                session = self._session(request.session)
                if session.turn is not None:
                    raise AidError("busy", f"{session.name!r} is in a turn")
                await self._set_hidden(session, None)
                await self._ensure_running(session)
                # The compaction holds the session as a turn does: a message arriving meanwhile waits for its
                # end, where the worker would refuse a wake turn as busy and the message would be lost.
                session.turn = request.id
                self._routes[request.id] = _Route(client, session.name)
                try:
                    await self._send_worker(session, request)
                except BaseException:
                    self._routes.pop(request.id, None)
                    session.turn = None
                    raise
                await self._publish_turn(session.name, request.id, "started", "compact")
                return None
            case AnswerPermission():
                session = self._session(request.session)
                self._checked_pending(session, request)
                self._routes[request.id] = _Route(client, session.name)
                supervisor = request.supervisor if self._granted(client, Grant.SUPERVISE) else None
                await self._send_worker(
                    session, request.model_copy(update={"plugin": client.plugin, "supervisor": supervisor})
                )
                return None
            case SetPermissions():
                session = self._session(request.session)
                await self._set_permissions(session, request)
                if not session.running:
                    return Done(id=request.id)
                self._routes[request.id] = _Route(client, session.name)
                await self._send_worker(session, request)
                return None
            case StartSession():
                session = self._session(request.session)
                await self._set_hidden(session, None)
                await self._ensure_running(session)
                if session.inbox and self._tg is not None:
                    self._tg.start_soon(self._deliver, session)
                return Done(id=request.id)
            case StopSession():
                await self._stop(self._session(request.session))
                return Done(id=request.id)
            case ChangeDirectory():
                session = self._session(request.session)
                cwd = await self._directory(session, request.cwd)
                await self._keep_limits(session, session.spec.model_copy(update={"cwd": cwd}), tenant)
                await self._move(session, cwd)
                session.directory_request = None  # A person's own move answers what the agent asked.
                return Done(id=request.id, data={"cwd": cwd})
            case SetSandbox():
                session = self._session(request.session)
                if isinstance(session.spec, NativeSpec):
                    await self._keep_limits(
                        session, session.spec.model_copy(update={"sandbox": request.sandbox}), tenant
                    )
                await self._set_sandbox(session, request.sandbox)
                return Done(id=request.id)
            case SetModel():
                session = self._session(request.session)
                if isinstance(session.spec, NativeSpec | ClaudeSdkSpec):
                    await self._keep_limits(session, session.spec.model_copy(update={"model": request.model}), tenant)
                await self._set_model(session, request.model)
                if not (session.running and session.sets_model):
                    return Done(id=request.id)
                self._routes[request.id] = _Route(client, session.name)
                await self._send_worker(session, request)
                return None
            case Rewind():
                await self._rewind(self._session(request.session), request)
                return Done(id=request.id)
            case GetMcpStatus() | ReconnectMcp():
                session = self._session(request.session)
                if not isinstance(session.spec, ClaudeSdkSpec | NativeSpec):
                    raise AidError("unsupported", f"{session.name!r} runs an ACP agent, which reports no MCP servers")
                if not session.running:
                    if isinstance(request, ReconnectMcp):
                        raise AidError("not_running", f"{session.name!r} is stopped; its servers connect when it runs")
                    return Done(id=request.id, data=McpServers(running=False).model_dump(mode="json"))
                self._routes[request.id] = _Route(client, session.name)
                await self._send_worker(session, request)
                return None
            case SetPlan():
                session = self._session(request.session)
                await self._set_plan(session, request.plan)
                if not session.running:
                    return Done(id=request.id)
                self._routes[request.id] = _Route(client, session.name)
                await self._send_worker(session, request)
                return None
            case SetSupervisor():
                await self._set_supervisor(self._session(request.session), request.supervisor)
                return Done(id=request.id)
            case SetTags():
                await self._set_tags(self._session(request.session), request.tags)
                return Done(id=request.id)
            case SetOwner():
                await self._set_owner(self._session(request.session), request.owner)
                return Done(id=request.id)
            case WithdrawMessage():
                await self._session(request.session).inbox.withdraw(request.seq, uuid.uuid4().hex)
                return Done(id=request.id)
            case AppendNote():
                session = self._session(request.session)
                await session.history.append(Note(text=request.text, by=client.plugin), uuid.uuid4().hex)
                return Done(id=request.id)
            case RequestDirectory():
                session = self._session(request.session)
                cwd = await self._directory(session, request.cwd)
                session.directory_request = DirectoryRequest(cwd=cwd, reason=request.reason)
                return Done(id=request.id, data={"cwd": cwd})
            case AnswerDirectory():
                session = self._session(request.session)
                if (asked := session.directory_request) is None or asked.approved:
                    raise AidError("no_pending", f"{session.name!r} waits on no directory request")
                if not request.approve:
                    session.directory_request = None
                    await self._tell(session, f"A person declined moving this session to {asked.cwd}.")
                    return Done(id=request.id)
                await self._keep_limits(session, session.spec.model_copy(update={"cwd": asked.cwd}), tenant)
                session.directory_request = asked.model_copy(update={"approved": True})
                await self._settle_directory(session)
                return Done(id=request.id)
            case DeleteSession():
                await self._delete(self._session(request.session))
                await self._delete_orphans()
                return Done(id=request.id)
            case AddPlugin():
                holder = self._keys.plugin(request.spec.public_key)
                if holder is not None and holder.name != request.spec.name:
                    raise AidError("exists", f"plugin {holder.name!r} holds that key")
                plugin_dir = anyio.Path(self._paths.plugin_dir(request.spec.name))
                await plugin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                await write_whole(plugin_dir / PLUGIN_FILE, request.spec.model_dump_json().encode())
                self._keys.plugins[request.spec.name] = request.spec
                self._autostarted.discard(request.spec.name)
                self._unwanted.discard(request.spec.name)
                self._call_targets.pop(request.spec.name, None)
                self._hooks.pop(request.spec.name, None)
                await self._reconcile_plugins()
                return Done(id=request.id)
            case ListPlugins():
                return Done(id=request.id, data=[s.model_dump(mode="json") for s in self._keys.plugins.values()])
            case RemovePlugin():
                if self._keys.plugins.pop(request.name, None) is None:
                    raise AidError("not_found", f"no plugin named {request.name!r}")
                if request.name in self._autostarted:
                    self._autostarted.discard(request.name)
                    self._unwanted.add(request.name)
                self._call_targets.pop(request.name, None)
                self._hooks.pop(request.name, None)
                await anyio.to_thread.run_sync(shutil.rmtree, self._paths.plugin_dir(request.name), True)
                await self._reconcile_plugins()
                return Done(id=request.id)
            case GetLive():
                session = self._session(request.session)
                chunk = LiveChunk(turn=session.live_turn, text=session.live)
                return Done(id=request.id, data=chunk.model_dump(mode="json"))
            case GetSummary():
                entries = await self._session(request.session).history.entries()
                summary = await anyio.to_thread.run_sync(summarize, entries)
                return Done(id=request.id, data=summary.model_dump(mode="json"))
            case GetHistory():
                session = self._session(request.session)
                if request.after is not None and request.wait:
                    with anyio.move_on_after(request.wait):
                        await session.history.wait_after(request.after)
                page = await session.history.page(before=request.before, after=request.after, limit=request.limit)
                return Done(id=request.id, data=page.model_dump(mode="json"))
            case CallPlugin():
                return Done(id=request.id, data=await self._call_plugin(request, client))
            case ServeCalls():
                if client.plugin is None:
                    raise AidError("forbidden", "only a plugin serves calls")
                if request.hooks and not self._granted(client, Grant.SUPERVISE):
                    raise AidError("forbidden", f"plugin {client.plugin!r} hooks nothing without supervise")
                self._call_targets[client.plugin] = client
                self._hooks[client.plugin] = frozenset(request.hooks)
                return Done(id=request.id)
            case ListModelSlots():
                return Done(id=request.id, data=[use.model_dump(mode="json") for use in self._slots.use()])
            case AcquireModelSlot():
                await self._slots.acquire(request.host, request.token, request.session or "")
                return Done(id=request.id)
            case ReleaseModelSlot():
                self._slots.release(request.token)
                return Done(id=request.id)
            case GetSpec():
                return Done(id=request.id, data=to_json(self._session(request.session).spec))
            case SetAttention():
                self._session(request.session).attention = request.text
                return Done(id=request.id)
            case PublishSupervision():
                self._session(request.event.session)
                await self._publish(
                    events.supervision_topic(request.event.session), request.event.model_dump_json().encode()
                )
                return Done(id=request.id)
            case Steer():
                raise AidError("forbidden", "only the daemon hands messages to a running turn")
            case CallResult():
                waiting = self._calls.get(request.call)
                if waiting is None or waiting[0] != client.plugin:
                    raise AidError("unknown_call", f"no call {request.call!r} waits on this plugin")
                del self._calls[request.call]
                waiting[1].send_nowait(request)
                return Done(id=request.id)

    def _cleared(self, client: _Peer) -> bool:
        """Whether `client` sees private sessions: the operator, a plugin holding `private`, a private session. A
        person only while the daemon runs without a policy, when each is the operator."""
        if client.agent_key is not None:
            return self._private(self._keys.agent_session(client.agent_key))
        if client.principal is not None:
            return self._policy is None
        return client.plugin is None or self._plugin_private(client.plugin)

    def _access(self, client: _Peer, actor: str | None) -> Access:
        """What `client` may do: a person by their roles, an agent as its session's owner, the rest as the
        operator. Plugins act for nobody (docs/multitenancy.md)."""
        if client.principal is not None:
            return self._with_spend(tenancy.access(self._policy, client.principal))
        if actor is not None and (session := self._sessions.get(actor)) is not None and session.spec.owner:
            owner = session.spec.owner
            return self._with_spend(tenancy.access(self._policy, self._principals.get(owner, Principal(user=owner))))
        return Access(user=None, unrestricted=True)

    def _tenant_check(self, held: Access, request: Request, actor: str | None, *, person: bool) -> None:
        """Refuse what `held` may not do: a person's op by its grants; for anyone, naming a session they cannot
        read, as `not_found`. An agent always reaches its own session."""
        owners = {name: session.spec.owner for name, session in self._sessions.items()}
        if person and (refused := tenancy.refusal(held, request, owners)) is not None:
            raise AidError(*refused)
        for name in _named(request):
            if name != actor and name in owners and not tenancy.sees(held, owners[name]):
                raise AidError("not_found", f"no session named {name!r}")

    async def _keep_limits(self, session: _Session, spec: AgentSpec, held: Access | None) -> None:
        """Refuse a change a restricted sender makes that leaves the owner's limits. The operator's and plugins'
        changes pass: the operator decides, and plugins act for it."""
        owner = session.spec.owner
        if held is None or owner is None or self._policy is None:
            return
        spec = await _resolved(spec)
        principal = self._principals.get(owner, Principal(user=owner))
        held_now = sum(1 for s in self._sessions.values() if s.spec.owner == owner) - 1
        if (why := tenancy.permits(self._policy, principal, spec, held=held_now, whole=False)) is not None:
            raise AidError("forbidden", why)

    async def _saw(self, principal: Principal) -> None:
        """Keep a person's groups for their agents, on disk too: an agent acts before its person logs in again."""
        if self._principals.get(principal.user) == principal:
            return
        self._principals[principal.user] = principal
        known = TypeAdapter(list[Principal]).dump_json(list(self._principals.values()))
        try:
            await anyio.Path(self._paths.state_dir).mkdir(parents=True, exist_ok=True)
            await write_whole(anyio.Path(self._paths.state_dir / PRINCIPALS_FILE), known)
        except OSError:
            log.exception("principals_write_failed")

    def _hide_private(self, request: Request) -> None:
        """Refuse a request naming a private session as if it did not exist: a refusal would confirm the name."""
        if isinstance(request, CreateSession) and is_private(request.spec):
            raise AidError("forbidden", "only the operator, private sessions and private plugins make one")
        for name in _named(request):
            if self._private(name):
                raise AidError("not_found", f"no session named {name!r}")

    def _private(self, name: str | None) -> bool:
        return name is not None and (session := self._sessions.get(name)) is not None and is_private(session.spec)

    def _plugin_private(self, plugin: str) -> bool:
        return (spec := self._keys.plugins.get(plugin)) is not None and Grant.PRIVATE in spec.grants

    def _granted(self, client: _Peer, grant: Grant) -> bool:
        spec = self._keys.plugins.get(client.plugin) if client.plugin is not None else None
        return spec is not None and grant in spec.grants

    async def _call_plugin(self, request: CallPlugin, client: _Peer) -> JsonValue:
        if self._private(request.caller) and not self._plugin_private(request.plugin):
            raise AidError("private", f"private session {request.caller!r} calls only plugins granted private")
        caller = self._sessions.get(request.caller) if request.caller is not None else None
        owner = caller.spec.owner if caller is not None else client.principal.user if client.principal else None
        invocation = Invocation(id="", caller=request.caller, method=request.method, args=request.args, owner=owner)
        return await self._invoke(request.plugin, invocation)

    async def _gate_message(self, request: SendMessage) -> None:
        """Ask every plugin hooking messages before accepting `request`: one refusal refuses it. A plugin that is
        gone or silent lets it through, so a broken plugin never stops messages."""
        hook = MessageHook(to=request.to, sender=request.sender, text=request.text)
        private = self._private(request.to) or self._private(request.sender)
        for plugin, hooked in list(self._hooks.items()):
            if "message" not in hooked or (private and not self._plugin_private(plugin)):
                continue
            invocation = Invocation(
                id="", caller=None, method="message", args=hook.model_dump(mode="json"), hook="message"
            )
            try:
                await self._invoke(plugin, invocation)
            except AidError as error:
                if error.code not in {"no_plugin", "plugin_timeout"}:
                    raise
                log.warning("message_hook_skipped", plugin=plugin, error=error.message)

    async def _invoke(self, plugin: str, invocation: Invocation) -> JsonValue:
        """Send `invocation` to `plugin` under a fresh id and wait for its answer."""
        target = self._call_targets.get(plugin)
        if target is None or plugin not in self._keys.plugins:
            raise AidError("no_plugin", f"no plugin {plugin!r} serves calls")
        call = uuid.uuid4().hex
        send, receive = anyio.create_memory_object_stream[CallResult](1)
        self._calls[call] = (plugin, send)
        try:
            await target.send(encode(invocation.model_copy(update={"id": call})))
            with anyio.fail_after(PLUGIN_CALL_TIMEOUT):
                result = await receive.receive()
        except TimeoutError:
            raise AidError("plugin_timeout", f"plugin {plugin!r} did not answer {invocation.method!r}") from None
        finally:
            self._calls.pop(call, None)
            send.close()
            receive.close()
        if result.code is not None:
            raise AidError(result.code, result.message)
        return result.data

    def _new_session(self, name: str, spec: AgentSpec) -> _Session:
        async def appended(entry: HistoryEntry) -> None:
            session.active_at = entry.at
            await self._publish_entry(name, entry)
            item = entry.item
            # A Usage naming another agent relays a fork's or child's turn, which its own session counted.
            if isinstance(item, Usage) and item.agent is None and item.cost is not None and session.spec.owner:
                await self._count_spend(session.spec.owner, item.cost, entry.at)

        history = HistoryLog(anyio.Path(self._paths.session_dir(name)) / HISTORY_FILE, on_append=appended)
        inbox = Inbox(anyio.Path(self._paths.session_dir(name)) / INBOX_FILE, history)
        session = _Session(name, spec, history, inbox, active_at=time.time())
        return session

    def _forget(self, session: _Session) -> bool:
        """Drop `session` from the table if it is still the one there. A delete and a failed first start can both
        hold it across an await; only the first to forget it removes its files, and a session made under the same
        name since is never touched."""
        if self._sessions.get(session.name) is not session:
            return False
        del self._sessions[session.name]
        return True

    async def _delete(self, session: _Session) -> None:
        # A start in flight ends first: a worker stopped before it has a handle would keep running.
        async with session.lock:
            await self._stop(session)
            forgotten = self._forget(session)
        if forgotten:
            await self._remove_files(session.name)

    async def _delete_orphans(self) -> None:
        """Delete every session whose `parent` is gone, then theirs. The parent leaves the table first, so a child
        created meanwhile is refused (`unknown_parent`) or already in the table for the next sweep."""
        while orphans := [s for s in self._sessions.values() if s.spec.parent and s.spec.parent not in self._sessions]:
            for orphan in orphans:
                log.info("orphan_deleted", session=orphan.name, parent=orphan.spec.parent)
                await self._delete(orphan)

    async def _remove_files(self, name: str) -> None:
        await anyio.to_thread.run_sync(shutil.rmtree, self._paths.session_dir(name), True)
        await anyio.to_thread.run_sync(
            Path(hook_socket(self._paths.runtime_dir, name).removeprefix("ipc://")).unlink, True
        )

    def _session(self, name: str) -> _Session:
        if (session := self._sessions.get(name)) is None:
            raise AidError("not_found", f"no session named {name!r}")
        return session

    def _check_supervisor(self, name: str, spec: AgentSpec) -> None:
        """The supervision link holds: the supervisor exists, is not this session, and closes no cycle."""
        supervisor = spec.supervisor
        if supervisor is None:
            return
        if supervisor == name:
            raise AidError("self_supervised", f"session {name!r} cannot supervise itself")
        if supervisor not in self._sessions:
            raise AidError("unknown_supervisor", f"session {name!r} names no supervisor {supervisor!r}")
        links = {other: session.spec.supervisor for other, session in self._sessions.items()}
        if supervision_cycle(links, name, supervisor):
            raise AidError("supervisor_cycle", f"supervising {name!r} by {supervisor!r} closes a cycle")
        if is_private(spec) and not is_private(self._sessions[supervisor].spec):
            raise AidError("private", f"private session {name!r} needs a private supervisor, not {supervisor!r}")

    async def _create(self, request: CreateSession, client: _Peer) -> None:
        if request.name in self._sessions:
            raise AidError("exists", f"session {request.name!r} already exists")
        request = await self._owned(request, client)
        self._check_supervisor(request.name, request.spec)
        if (parent := request.spec.parent) is not None:
            if parent not in self._sessions:
                raise AidError("unknown_parent", f"session {request.name!r} names no parent {parent!r}")
            # Children's results reach their parents, and parents prompt children: both or neither are private.
            if is_private(request.spec) != is_private(self._sessions[parent].spec):
                raise AidError("private", f"session {request.name!r} and its parent {parent!r} differ in privacy")
        session = self._new_session(request.name, request.spec)
        self._sessions[session.name] = session
        session_dir = anyio.Path(self._paths.session_dir(session.name))
        try:
            # Held from the first file to the first start: a delete waits on it, so it never removes the directory
            # under these writes.
            async with session.lock:
                await session_dir.mkdir(mode=SESSION_DIR_MODE, parents=True, exist_ok=True)
                await write_whole(session_dir / SPEC_FILE, AgentSpecAdapter.dump_json(request.spec))
                await session.inbox.initialize()
                await self._start(session)
        except BaseException:
            if self._forget(session):
                await self._remove_files(session.name)
            raise

    async def _owned(self, request: CreateSession, client: _Peer) -> CreateSession:
        """`request` with its owner stamped, checked against the owner's limits. A child takes its parent's owner,
        whoever creates it; a person's own session is theirs; the operator and plugins name one or none. A
        person's create is checked whole, a plugin's child for what it can move (`tenancy.spec_problems`)."""
        spec = request.spec
        parent = self._sessions.get(spec.parent) if spec.parent is not None else None
        if parent is not None:
            owner = parent.spec.owner
        elif client.principal is not None:
            owner = client.principal.user
        else:
            owner = spec.owner
        spec = spec.model_copy(update={"owner": owner})
        checked = client.principal is not None or (client.plugin is not None and parent is not None)
        if owner is not None and self._policy is not None and checked:
            person = client.principal
            principal = person if person is not None and person.user == owner else self._principals.get(owner)
            principal = principal or Principal(user=owner)
            count = sum(1 for s in self._sessions.values() if s.spec.owner == owner)
            whole = client.principal is not None
            why = tenancy.permits(self._policy, principal, await _resolved(spec), held=count, whole=whole)
            if why is not None:
                raise AidError("forbidden", why)
        return request.model_copy(update={"spec": spec})

    async def _send_message(self, request: SendMessage) -> None:
        session = self._session(request.to)
        if request.sender == session.name:
            raise AidError("to_self", f"{session.name!r} cannot message itself")
        if self._private(request.sender) and not is_private(session.spec):
            raise AidError("private", f"private session {request.sender!r} messages only private sessions")
        await self._gate_message(request)
        await self._set_hidden(session, None)
        await self._accept_message(
            session,
            MessageEntry(sender=request.sender, text=request.text, delivery=request.delivery),
            request.id,
            request.usage,
        )

    async def _live(self, session: _Session, text: str) -> None:
        """Hold the newest `usertee` output of the running turn and publish it. A new turn starts afresh: the
        output a page opened mid-command needs is this turn's."""
        if session.live_turn != session.turn:
            session.live, session.live_turn = "", session.turn
        session.live = (session.live + text)[-LIVE_LIMIT:]
        chunk = LiveChunk(turn=session.turn, text=text)
        await self._publish(events.live_topic(session.name), chunk.model_dump_json().encode())

    async def _notify(self, session: _Session, reply: Notify) -> None:
        """A worker's watch fired: record its report and wake the session, like a message but from no person
        or session. A worker whose session is gone notifies nothing."""
        await self._accept_message(
            session, MessageEntry(sender=f"{BACKGROUND_SENDER}{reply.task_id}", text=reply.text), uuid.uuid4().hex
        )

    async def _woke(self, session: _Session, reply: Woke) -> None:
        """The engine started a turn by itself: routed as a wake turn, which only history and watchers see. A turn
        the daemon holds meanwhile (a prompt the busy worker refuses, a work turn) keeps the session's place until
        it ends (`_end_turn`)."""
        self._routes[reply.turn] = _Route(None, session.name, Recorder(session.history, reply.turn))
        current = session.turn is None
        if current:
            session.turn = reply.turn
        else:
            session.woke = reply.turn
        try:
            await session.history.append(Lifecycle(event="woke", detail=reply.detail), reply.turn)
        except OSError:
            log.exception("record_turn_failed", session=session.name, turn=reply.turn)
        if current:
            await self._publish_turn(session.name, reply.turn, "started", "woke")

    async def _accept_message(
        self, session: _Session, message: MessageEntry, turn: str, usage: Usage | None = None
    ) -> None:
        """Record a message for the session and wake it: a turn of its own when idle, the next one when a
        turn runs. `usage`, the sender's tokens for it, follows the message in the history."""
        if self._tg is None:
            raise RuntimeError("daemon is not serving")
        await session.inbox.accept(message, turn)
        if usage is not None:
            await session.history.append(usage, turn)
            session.note(usage)
        session.mail.set()
        # The sender is often an agent mid-turn, waiting on its tool call: it gets its answer before the wake.
        self._tg.start_soon(self._wake, session)

    async def _wake(self, session: _Session) -> None:
        if not self._serving:
            return
        if session.turn is not None and session.steers:
            await self._steer(session)
            return
        await self._deliver(session)

    async def _steer(self, session: _Session) -> None:
        """Hand interrupting messages to the running turn. The claim stays open until the worker answers: Done
        finishes it, anything else returns the batch to wait for the turn's end, which wakes as usual."""
        async with session.dispatch:
            turn = session.turn
            if not self._serving or turn is None or not session.steers or not session.inbox.ready(interrupts_only=True):
                return
            request = Steer(session=session.name, turn=turn, text="")
            messages = await session.inbox.claim(request.id, interrupts_only=True)
            if not messages:
                await session.inbox.finish(request.id)
                return
            request = request.model_copy(update={"text": arrived(messages)})
            waiter = _Waiter(session.name)
            self._waiting[request.id] = waiter
            try:
                await self._send_worker(session, request)
                await waiter.answered.wait()
            except zmq.ZMQError:
                log.warning("steer_unsent", session=session.name, exc_info=True)
            finally:
                self._waiting.pop(request.id, None)
            if isinstance(waiter.reply, Done):
                await session.inbox.finish(request.id)
                return
            await session.inbox.release(request.id)
        # The turn may have ended while the worker answered: its end found nothing to wake for.
        if session.turn is None:
            await self._deliver(session)

    async def _deliver(self, session: _Session) -> None:
        """Hand the inbox to a turn of its own, unless a turn is running: its end calls this again."""
        async with session.dispatch:
            await self._start_wake(session)

    async def _start_wake(self, session: _Session) -> None:
        if not self._serving or session.turn is not None or not session.inbox:
            return
        if (spent := self._over_budget(session)) is not None:
            # The messages wait in the inbox: a prompt or a message after the budget renews wakes the session.
            log.info("wake_over_budget", session=session.name, why=spent)
            return
        request = Prompt(session=session.name, text="")
        session.turn = request.id
        recorder = Recorder(session.history, request.id)
        claimed = False
        sent = False
        try:
            await self._ensure_running(session)
            messages = await session.inbox.claim(request.id)
            claimed = True
            request = request.model_copy(update={"text": wake_prompt(messages)})
            self._routes[request.id] = _Route(None, session.name, recorder)
            await self._send_worker(session, request)
            sent = True
            await self._publish_turn(session.name, request.id, "started", "wake")
        except (AidError, zmq.ZMQError) as error:
            log.exception("deliver_failed", session=session.name)
            self._routes.pop(request.id, None)
            session.turn = None
            rejected = claimed and not sent and isinstance(error, zmq.ZMQError)
            if rejected:
                await session.inbox.release(request.id)
            await self._record(
                _Route(None, session.name, recorder),
                Failure(
                    id=request.id,
                    code="delivery_uncertain" if claimed and not rejected else "undelivered",
                    message=str(error),
                ),
            )
            await session.inbox.finish(request.id)
            session.attention = "Message delivery failed; inspect history before retrying"
        except BaseException:
            self._routes.pop(request.id, None)
            session.turn = None
            raise
        await self._publish_changes()

    async def _publish_turn(self, name: str, turn: str, phase: Literal["started", "ended"], reason: str) -> None:
        """A turn's boundary on its session's turn topic. Started publishes once the worker holds the prompt —
        a turn that never reaches a worker never starts — and every started has its ended."""
        await self._publish(
            events.turn_topic(name), TurnEvent(turn=turn, phase=phase, reason=reason).model_dump_json().encode()
        )

    async def _end_turn(self, name: str, turn: str, reason: str) -> None:
        session = self._sessions.get(name)
        if session is None:
            return
        if session.turn != turn:
            if session.woke == turn:
                session.woke = None  # Ended before the turn ahead of it: never started, so never ended.
            return
        await session.inbox.finish(turn)
        session.turn = None
        if session.woke is not None:
            # Its permission requests stay: they are the engine's turn's, which goes on.
            session.turn, session.woke, session.work_until = session.woke, None, None
            await self._publish_turn(name, turn, "ended", reason)
            await self._publish_turn(name, session.turn, "started", "woke")
            return
        session.permissions.clear()
        await self._publish_turn(name, turn, "ended", reason)
        if session.directory_request is not None and session.directory_request.approved and self._tg is not None:
            # The move restarts the worker; its message, and what else waits, are delivered after it.
            self._tg.start_soon(self._settle_directory, session)
        elif session.restart_pending and self._tg is not None:
            self._tg.start_soon(self._settle_restart, session)
        elif session.inbox and self._tg is not None:
            self._tg.start_soon(self._deliver, session)

    async def _directory(self, session: _Session, cwd: str) -> str:
        """`cwd` as an existing directory's absolute path; relative to the session's own, `~` the home."""
        target = await (anyio.Path(session.spec.cwd) / await anyio.Path(cwd).expanduser()).resolve()
        if not await target.is_dir():
            raise AidError("not_a_directory", f"{cwd!r} is not a directory")
        return str(target)

    async def _record_tools(self, session: _Session, tools: list[SessionTool]) -> None:
        """Keep a worker's tool list, on disk too; an empty one (a backend that has not learned them yet) keeps
        the last."""
        if not tools:
            return
        session.tools = tools
        try:
            await write_whole(
                anyio.Path(self._paths.session_dir(session.name)) / TOOLS_FILE, SessionToolsAdapter.dump_json(tools)
            )
        except OSError:
            log.exception("record_tools_failed", session=session.name)

    async def _learn_tool(self, session: _Session, item: HistoryItem) -> None:
        """ACP lists no tools up front: a permission request names one, and the session keeps it."""
        match session.spec, item:
            case AcpSpec(), PermissionRequest(tool_name=str(name)):
                learned = SessionTool(name=name, group=tool_group(name, "agent"), asks=True)
            case _:
                return
        if all(tool.name != learned.name for tool in session.tools):
            await self._record_tools(session, [*session.tools, learned])

    async def _set_permissions(self, session: _Session, request: SetPermissions) -> None:
        async with session.spec_lock:
            spec = session.spec
            update: dict[str, object] = {"permission": request.default} if request.default else {}
            if request.tools:
                tools = dict(spec.tool_permissions)
                for name, mode in request.tools.items():
                    if mode is None:
                        tools.pop(name, None)
                    else:
                        tools[name] = mode
                update["tool_permissions"] = tools
            spec = spec.model_copy(update=update)
            await write_whole(
                anyio.Path(self._paths.session_dir(session.name)) / SPEC_FILE, AgentSpecAdapter.dump_json(spec)
            )
            session.spec = spec

    async def _move(self, session: _Session, cwd: str) -> None:
        """Save the session's new working directory and restart a running worker there. Its agent session carries
        on: native history is aid's, and Claude Code resumes in another directory (measured 2.1.310)."""
        if session.busy:
            raise AidError("busy", f"{session.name!r} is in a turn; move it when the turn ends")
        async with session.spec_lock:
            spec = session.spec.model_copy(update={"cwd": cwd})
            await write_whole(
                anyio.Path(self._paths.session_dir(session.name)) / SPEC_FILE, AgentSpecAdapter.dump_json(spec)
            )
            running = session.running
            await self._stop(session)
            session.spec = spec
        await session.history.append(Lifecycle(event="moved", detail=cwd), uuid.uuid4().hex)
        if running:
            try:
                await self._ensure_running(session)
            except AidError:
                # Moved all the same: the next prompt starts it there, and shows why it fails.
                log.exception("restart_after_move_failed", session=session.name)

    async def _set_sandbox(self, session: _Session, box: Sandbox | None) -> None:
        if not isinstance(session.spec, NativeSpec):
            raise AidError("unsupported", f"{session.name!r} is not native: only native sessions run sandboxed")
        if box is not None:
            # Refused now, not as a worker that fails to start; under the environment that worker gets.
            await sandbox.check(box, session.spec.cwd, {**os.environ, **session.spec.env})
        async with session.spec_lock:
            spec = session.spec.model_copy(update={"sandbox": box})
            await write_whole(
                anyio.Path(self._paths.session_dir(session.name)) / SPEC_FILE, AgentSpecAdapter.dump_json(spec)
            )
            session.spec = spec
        detail = "off" if box is None else box.model_dump_json(exclude_defaults=True)
        await session.history.append(Lifecycle(event="sandboxed", detail=detail), uuid.uuid4().hex)
        if session.running:
            session.restart_pending = True
            await self._settle_restart(session)

    async def _set_model(self, session: _Session, model: str) -> None:
        if isinstance(session.spec, AcpSpec):
            raise AidError("unsupported", f"{session.name!r} runs an ACP agent, which picks its own model")
        async with session.spec_lock:
            spec = session.spec.model_copy(update={"model": model})
            await write_whole(
                anyio.Path(self._paths.session_dir(session.name)) / SPEC_FILE, AgentSpecAdapter.dump_json(spec)
            )
            session.spec = spec
        await session.history.append(Lifecycle(event="model", detail=model), uuid.uuid4().hex)
        if session.running and not session.sets_model:
            session.restart_pending = True
            await self._settle_restart(session)

    async def _set_plan(self, session: _Session, plan: bool) -> None:
        if not isinstance(session.spec, ClaudeSdkSpec):
            raise AidError("unsupported", f"{session.name!r} is not a claude-sdk session: only Claude Code plans")
        async with session.spec_lock:
            spec = session.spec.model_copy(update={"plan": plan})
            await write_whole(
                anyio.Path(self._paths.session_dir(session.name)) / SPEC_FILE, AgentSpecAdapter.dump_json(spec)
            )
            session.spec = spec
        await session.history.append(Lifecycle(event="planning", detail="on" if plan else "off"), uuid.uuid4().hex)

    async def _rewind(self, session: _Session, request: Rewind) -> None:
        """Have the worker go back to the end of `request.turn`, then mark it in the history, which keeps the turns
        after it."""
        if session.busy:
            raise AidError("busy", f"{session.name!r} is in a turn; rewind when it ends")
        outputs = [
            entry.item
            for entry in await session.history.entries()
            if entry.turn == request.turn and isinstance(entry.item, Output)
        ]
        if not outputs:
            raise AidError("not_found", f"{session.name!r} has no turn {request.turn!r} that ended")
        if (anchor := outputs[-1].anchor) is None:
            raise AidError("unsupported", f"turn {request.turn!r} of {session.name!r} cannot be gone back to")
        await self._ensure_running(session)
        sent = request.model_copy(update={"anchor": anchor})
        waiter = _Waiter(session.name)
        self._waiting[sent.id] = waiter
        try:
            await self._send_worker(session, sent)
            await waiter.answered.wait()
        finally:
            self._waiting.pop(sent.id, None)
        match waiter.reply:
            case Failure(code=code, message=message):
                raise AidError(code, message)
            case None:
                raise AidError("worker_exited", f"{session.name!r} exited before it went back")
            case Done():
                await session.history.append(Lifecycle(event="rewound", detail=request.turn), uuid.uuid4().hex)

    async def _set_supervisor(self, session: _Session, supervisor: str | None) -> None:
        async with session.spec_lock:
            spec = session.spec.model_copy(update={"supervisor": supervisor})
            self._check_supervisor(session.name, spec)
            await write_whole(
                anyio.Path(self._paths.session_dir(session.name)) / SPEC_FILE, AgentSpecAdapter.dump_json(spec)
            )
            session.spec = spec
        await session.history.append(Lifecycle(event="supervised", detail=supervisor or "off"), uuid.uuid4().hex)

    def _work(self, name: str, turn: str) -> _Session:
        session = self._session(name)
        if session.turn != turn or session.work_until is None:
            raise AidError("no_work", f"{name!r} has no open work turn {turn!r}")
        return session

    async def _expire_work(self) -> None:
        """Close work turns whose driver stopped renewing them: a session must not show working forever."""
        while True:
            await anyio.sleep(WORK_CHECK)
            now = time.monotonic()
            expired = [s for s in self._sessions.values() if s.work_until is not None and s.work_until < now]
            for session in expired:
                if (turn := session.turn) is not None:
                    log.warning("work_expired", session=session.name)
                    session.work_until = None
                    await self._end_turn(session.name, turn, "expired")
            if expired:
                await self._publish_changes()

    async def _set_hidden(self, session: _Session, reason: str | None) -> None:
        if reason == session.hidden:
            return
        hidden_file = anyio.Path(self._paths.session_dir(session.name)) / HIDDEN_FILE
        if reason is None:
            await hidden_file.unlink(missing_ok=True)
        else:
            await hidden_file.write_text(reason)
        session.hidden = reason

    async def _set_tags(self, session: _Session, tags: Mapping[str, str | None]) -> None:
        async with session.spec_lock:
            kept = {key: value for key, value in session.spec.tags.items() if key not in tags}
            merged = kept | {key: value for key, value in tags.items() if value is not None}
            spec = session.spec.model_copy(update={"tags": merged})
            await write_whole(
                anyio.Path(self._paths.session_dir(session.name)) / SPEC_FILE, AgentSpecAdapter.dump_json(spec)
            )
            session.spec = spec

    async def _set_owner(self, root: _Session, owner: str | None) -> None:
        """`root` and every session under it change hands together: a child always has its parent's owner."""
        tree = {root.name}
        while grown := {s.name for s in self._sessions.values() if s.spec.parent in tree} - tree:
            tree |= grown
        for name in sorted(tree):
            session = self._sessions[name]
            async with session.spec_lock:
                spec = session.spec.model_copy(update={"owner": owner})
                await write_whole(
                    anyio.Path(self._paths.session_dir(session.name)) / SPEC_FILE, AgentSpecAdapter.dump_json(spec)
                )
                session.spec = spec

    async def _settle_restart(self, session: _Session) -> None:
        """Restart a worker whose spec changed under it, once no turn runs; then deliver what waits."""
        if not session.restart_pending or session.busy:
            return
        session.restart_pending = False
        await self._stop(session)
        try:
            await self._ensure_running(session)
        except AidError:
            # Saved all the same: the next prompt starts it, and shows why it fails.
            log.exception("restart_failed", session=session.name)
        if session.inbox and self._tg is not None:
            self._tg.start_soon(self._deliver, session)
        await self._publish_changes()

    async def _settle_directory(self, session: _Session) -> None:
        """Carry out an approved directory request once no turn runs, and tell the agent how it went."""
        asked = session.directory_request
        if asked is None or not asked.approved or session.busy:
            return
        session.directory_request = None
        try:
            await self._move(session, asked.cwd)
        except (AidError, OSError) as error:
            # A daemon task: a failed move is this session's, never the daemon's.
            log.exception("move_failed", session=session.name, cwd=asked.cwd)
            await self._tell(session, f"Moving this session to {asked.cwd} was approved, but failed: {error}")
        else:
            await self._tell(
                session, f"A person approved the move: this session's working directory is now {asked.cwd}."
            )
        await self._publish_changes()

    async def _tell(self, session: _Session, text: str) -> None:
        """A message from aid itself about the session's own state; it reads plainly, and wakes the session."""
        await self._accept_message(session, MessageEntry(sender=f"{AID_SENDER}directory", text=text), uuid.uuid4().hex)

    def _checked_pending(self, session: _Session, answer: AnswerPermission) -> PermissionRequest:
        """The permission request an answer may settle: still waited on, with one of its own options, or a form
        with answers that fit it. Text with no pick is the whole answer, and only the ask_user tool reads answer
        text: a permission gate answers allow or deny, and anywhere else the text alone would read as a cancel
        while its words went nowhere."""
        option_id, text = answer.option_id, answer.text
        if (pending := session.permissions.get(answer.request_id)) is None:
            raise AidError("no_pending", f"{session.name!r} waits on no permission request {answer.request_id}")
        if option_id is not None and option_id not in {o.option_id for o in pending.options}:
            raise AidError("no_option", f"the request has no option {option_id!r}")
        if answer.answers is not None:
            if option_id is not None or text is not None:
                raise AidError("bad_answers", "answers go alone, with no option or text")
            if (problem := answers_problem(pending, answer.answers)) is not None:
                raise AidError("bad_answers", problem)
        elif (
            option_id is None
            and text is not None
            and (not isinstance(session.spec, NativeSpec) or pending.tool_name != "ask_user")
        ):
            raise AidError("no_text", f"{session.name!r} takes an option, not free text; pick one or cancel")
        return pending

    def _launcher_for(self, session: _Session) -> Launcher:
        """Who starts this session's worker: its own command wins, else the daemon's launcher."""
        if (command := session.spec.worker_command) is not None:
            if not self._allow_worker_command:
                raise AidError(
                    "forbidden",
                    "this daemon does not allow per-session worker commands (aid daemon --allow-worker-command)",
                )
            try:
                trust_pem = Path(session.spec.worker_ca).read_text() if session.spec.worker_ca else ""
            except OSError as error:
                raise AidError("worker_ca", f"cannot read {session.spec.worker_ca}: {error}") from error
            return CommandLauncher(command, session.spec.worker_endpoint or self._paths.workers, trust_pem=trust_pem)
        return self._launcher

    async def _ensure_running(self, session: _Session) -> None:
        async with session.lock:
            await self._start(session)

    async def _start(self, session: _Session) -> None:
        """`_ensure_running` with `session.lock` already held."""
        if session.running:
            return
        if self._tg is None:
            raise RuntimeError("daemon is not serving")
        session.ready = anyio.Event()
        session.exited = anyio.Event()
        session.start_failed = anyio.Event()
        session.start_error = None
        session.peer = None
        keys = self._keys.issue(session.name)
        agent_keys = self._keys.issue_agent(session.name)
        args = WorkerArgs(
            endpoint=self._paths.workers,
            trust_pem="",
            server_key=self._keys.server.public,
            public_key=keys.public,
            secret_key=keys.secret,
            agent_public_key=agent_keys.public,
            agent_secret_key=agent_keys.secret,
            name=session.name,
            spec_json=AgentSpecAdapter.dump_json(session.spec).decode(),
            state_dir=str(self._paths.session_dir(session.name)),
            daemon_runtime_dir=str(self._paths.runtime_dir),
            daemon_state_dir=str(self._paths.state_dir),
            model_slots=json.dumps(self._slots.capacities()),
        )
        try:
            handle = await self._launcher_for(session).launch(args)
        except BaseException as error:
            self._keys.revoke(session.name, keys.public)
            self._keys.revoke_agent(session.name, agent_keys.public)
            if not isinstance(error, Exception) or isinstance(error, AidError):
                raise
            # A launcher fault is this session's failed start, not the daemon's: wakes run as daemon tasks.
            log.exception("launch_failed", session=session.name)
            raise AidError("start_failed", f"{session.name!r} did not launch: {error!r}") from error
        session.handle = handle
        self._tg.start_soon(self._watch, session, handle, keys.public, agent_keys.public)
        try:
            with anyio.move_on_after(START_TIMEOUT) as scope:
                await session.ready.wait()
        except anyio.get_cancelled_exc_class():
            # `_create` forgets a session whose start is cancelled, so `_stop_all` can miss it, and the
            # shielded `_watch` would wait on this worker forever.
            handle.kill()
            raise
        if scope.cancelled_caught:
            handle.kill()
            raise AidError("start_timeout", f"worker for {session.name!r} sent no hello in {START_TIMEOUT}s")
        if session.exited.is_set() and not session.start_failed.is_set():
            # The worker's StartFailed and its exit take different paths here, so the exit can win.
            with anyio.move_on_after(START_ERROR_GRACE):
                await session.start_failed.wait()
        if session.start_error is not None:
            raise AidError("start_failed", f"{session.name!r} did not start: {session.start_error}")
        if session.exited.is_set():
            raise AidError("worker_exited", f"worker for {session.name!r} exited with {session.exit_code}")

    async def _watch(self, session: _Session, handle: WorkerHandle, public_key: str, agent_key: str) -> None:
        # Shielded: shutdown cancels this task group, but `_stop_all` still waits on `exited`.
        # `_stop` kills a worker that does not exit, so the wait always ends.
        with anyio.CancelScope(shield=True):
            code = await handle.wait()
            self._keys.revoke(session.name, public_key)
            self._keys.revoke_agent(session.name, agent_key)
            log.info("worker_exited", session=session.name, pid=handle.pid, code=code)
            self._slots.release_session(session.name)
            session.exit_code = code
            if session.handle is handle:
                session.handle = None
                session.peer = None
                session.steers = session.sets_model = False
            for waiter in self._waiting.values():
                if waiter.session == session.name:
                    waiter.answered.set()
            for request_id, route in list(self._routes.items()):
                if route.session == session.name:
                    del self._routes[request_id]
                    failure = Failure(id=request_id, code="worker_exited", message=f"worker exited with {code}")
                    if route.client is not None:
                        await route.client.send(encode(failure))
                    await self._record(route, failure)
            # Messages still in the inbox wait for the next turn to end or the next message: a wake now could
            # start a crashing worker again and again.
            if session.turn is not None:
                with contextlib.suppress(zmq.ZMQError):
                    await self._publish_turn(session.name, session.turn, "ended", "worker_exited")
                session.turn, session.work_until = None, None
            session.woke = None
            session.permissions.clear()
            session.attention = None
            with contextlib.suppress(zmq.ZMQError):  # Shutting down: nobody is subscribed any more.
                await self._publish_changes()
            session.exited.set()
            session.ready.set()

    async def _stop(self, session: _Session) -> None:
        handle = session.handle
        if handle is None or session.exited.is_set():
            return
        try:
            await self._send_worker(session, StopSession(session=session.name))
        except zmq.ZMQError:
            log.warning("worker_stop_failed", session=session.name, exc_info=True)
        with anyio.move_on_after(STOP_TIMEOUT):
            await session.exited.wait()
        if not session.exited.is_set():
            log.warning("worker_kill", session=session.name, after=STOP_TIMEOUT)
            handle.kill()
            # Bounded: asyncio's runner, ending the loop on a BaseException, cancels every task natively, shield or
            # not, and a watcher cancelled so never sets `exited` (measured 2026-11-15: the daemon hung here).
            with anyio.move_on_after(STOP_TIMEOUT):
                await session.exited.wait()
            if not session.exited.is_set():
                log.error("worker_unwatched", session=session.name, pid=handle.pid)

    async def _worker_loop(self) -> None:
        while True:
            frames = await self._workers.recv_multipart(copy=False)
            if len(frames) != 2:
                log.warning("worker_frames_dropped", frames=len(frames))
                continue
            peer, frame = frames
            # The session the ZAP handler named for this connection's key.
            name = frame.get("User-Id")  # pyright: ignore[reportArgumentType] -- pyzmq's stub knows only the int options; libzmq also takes metadata names  # pyrefly: ignore[bad-argument-type]
            if not isinstance(name, str):
                raise TypeError(f"User-Id is {name!r}")
            payload = frame.bytes
            if name.startswith(AGENT_ID_PREFIX):
                client = _Peer(self._worker_clients, peer.bytes, agent_key=name.removeprefix(AGENT_ID_PREFIX))
                try:
                    request = decode_request(payload)
                except ValidationError:
                    failure = Failure(id=request_id(payload), code="invalid_request", message="invalid agent request")
                    await client.send(encode(failure))
                    continue
                if self._tg is None:
                    raise RuntimeError("daemon is not serving")
                self._tg.start_soon(self._handle, client, request)
                continue
            try:
                reply = decode_reply(payload)
            except ValidationError:
                log.exception("invalid_worker_reply", session=name)
                continue
            if (
                isinstance(reply, Event | Done | Failure)
                and (route := self._routes.get(reply.id)) is not None
                and route.session != name
            ):
                log.warning("worker_reply_mismatch", worker=name, session=route.session, id=reply.id)
                continue
            match reply:
                case Hello():
                    if (session := self._sessions.get(name)) is not None:
                        log.info("worker_ready", session=name, pid=reply.started.pid)
                        session.peer = peer.bytes
                        session.started = reply.started
                        session.steers = reply.steers
                        session.sets_model = reply.sets_model
                        if reply.tools:
                            session.tools = reply.tools  # Before `ready`: whoever waits on it reads them.
                        session.ready.set()
                        try:
                            await session.history.append(reply.started, uuid.uuid4().hex)
                        except OSError:
                            log.exception("record_start_failed", session=name)
                        # Written after Started: a prompt waiting on `ready` must not be recorded ahead of it.
                        await self._record_tools(session, reply.tools)
                case ToolsReported():
                    if (session := self._sessions.get(name)) is not None:
                        await self._record_tools(session, reply.tools)
                case StartFailed():
                    if (session := self._sessions.get(name)) is not None:
                        log.warning("worker_start_failed", session=name, error=reply.message)
                        session.start_error = reply.message
                        session.start_failed.set()
                        session.ready.set()
                case Observed():
                    if (session := self._sessions.get(name)) is not None:
                        session.note(reply.item)
                        try:
                            await session.history.append(reply.item, reply.turn)
                        except OSError:
                            log.exception("record_turn_failed", session=name, turn=reply.turn)
                        await self._learn_tool(session, reply.item)
                case Notify():
                    if (session := self._sessions.get(name)) is not None:
                        await self._notify(session, reply)
                case ChannelMessage():
                    if (session := self._sessions.get(name)) is not None:
                        await self._accept_message(
                            session,
                            MessageEntry(sender=f"{CHANNEL_SENDER}{reply.server}", text=reply.text),
                            uuid.uuid4().hex,
                        )
                case Woke():
                    if (session := self._sessions.get(name)) is not None:
                        await self._woke(session, reply)
                case Live():
                    if (session := self._sessions.get(name)) is not None:
                        await self._live(session, reply.text)
                case Event():
                    if (route := self._routes.get(reply.id)) is not None:
                        if route.client is not None:
                            await route.client.send(payload)
                        if (session := self._sessions.get(name)) is not None:
                            session.note(reply.event)
                            await self._learn_tool(session, reply.event)
                        await self._record(route, reply)
                        if isinstance(reply.event, TextDelta | ThoughtDelta):
                            # After recording: a delta of a new block flushes the last one to history first, and a
                            # page drops its streamed rows when that entry lands, so the delta must follow it.
                            chunk = StreamChunk(turn=reply.id, event=reply.event)
                            await self._publish(events.stream_topic(route.session), chunk.model_dump_json().encode())
                case Done() | Failure() if (waiter := self._waiting.get(reply.id)) is not None:
                    if waiter.session == name:
                        waiter.reply = reply
                        waiter.answered.set()
                case Done() | Failure():
                    if (route := self._routes.pop(reply.id, None)) is not None:
                        # The reply tells its client the turn is over: a prompt sent on it found the turn still
                        # running while the end was being recorded.
                        await self._record(route, reply)
                        if (
                            isinstance(reply, Failure)
                            and reply.code == "busy"
                            and (session := self._sessions.get(name)) is not None
                        ):
                            # Sent as the engine woke by itself (`_woke`): the worker took nothing, so what the
                            # turn claimed waits for the engine's turn to end.
                            await session.inbox.release(reply.id)
                        reason = "done" if isinstance(reply, Done) else reply.code
                        await self._end_turn(route.session, reply.id, reason)
                        if route.client is not None:
                            await route.client.send(payload)
                case Invocation():
                    log.warning("worker_sent_invocation", worker=name)
            # A turn streams many deltas a second, and they change no status.
            if not (isinstance(reply, Event) and isinstance(reply.event, TextDelta | ThoughtDelta)):
                await self._publish_changes()

    async def _record(self, route: _Route, reply: Event | Done | Failure) -> None:
        """Write a reply to the turn's history, after the client has it. A disk error loses history, not the turn."""
        if route.recorder is None:
            return
        try:
            match reply:
                case Event():
                    await route.recorder.event(reply.event)
                case Done():
                    await route.recorder.flush()
                case Failure():
                    await route.recorder.error(reply.code, reply.message)
        except OSError:
            log.exception("history_write_failed", session=route.session)
            return
        if isinstance(reply, Event):
            match reply.event:
                case ToolCall() as call:
                    topic, envelope = events.tool_topic(route.session), ToolEvent(turn=reply.id, call=call)
                case PermissionRequest() as request:
                    topic, envelope = (
                        events.permission_topic(route.session),
                        PermissionEvent(turn=reply.id, request=request),
                    )
                case PermissionDecision() as decision:
                    topic, envelope = (
                        events.permission_topic(route.session),
                        PermissionEvent(turn=reply.id, decision=decision),
                    )
                case _:
                    return
            await self._publish(topic, envelope.model_dump_json().encode())


async def run(
    paths: Paths,
    launcher: Launcher,
    *,
    workers_listen: Sequence[str] = (),
    allow_worker_command: bool = False,
    model_slots: Mapping[str, int] | None = None,
    policy: tenancy.Policy | None = None,
) -> None:
    await Daemon(
        paths,
        launcher,
        workers_listen=workers_listen,
        allow_worker_command=allow_worker_command,
        model_slots=model_slots,
        policy=policy,
    ).serve()
