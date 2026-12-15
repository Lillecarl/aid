"""Worker: hosts one agent session and serves the daemon over a zmq DEALER socket.

`main` takes only strings and touches no process-wide state (cwd, environ,
signals), so a subinterpreter can run it as well as a forked process. The
launcher owns process-wide setup.
"""

from __future__ import annotations

import json
import sys
import uuid
from contextlib import AsyncExitStack
from pathlib import Path
from typing import TYPE_CHECKING, cast

import anyio
import anyio.to_thread
import structlog
import zmq
import zmq.asyncio

from aid.backends import open_backend
from aid.backends.base import (
    ChannelBackend,
    CompactionBackend,
    McpBackend,
    ModelBackend,
    PermissionBackend,
    PlanBackend,
    RewindBackend,
    SteerBackend,
    ToolPolicyBackend,
    WakingBackend,
    WatchBackend,
)
from aid.protocol import (
    AidError,
    AnswerPermission,
    Cancel,
    ChannelMessage,
    CompactSession,
    Done,
    Event,
    Failure,
    GetMcpStatus,
    Hello,
    Lifecycle,
    Live,
    Notify,
    Observed,
    Prompt,
    ReconnectMcp,
    Rewind,
    SetModel,
    SetPermissions,
    SetPlan,
    StartFailed,
    Steer,
    StopSession,
    ToolsReported,
    Woke,
    decode_request,
    encode,
)
from aid.spec import AgentSpecAdapter, NativeSpec
from aid.zap import Keypair, connect_curve
from aid_agent.attachments import decoded

if TYPE_CHECKING:
    from collections.abc import Callable

    from anyio.abc import TaskGroup
    from pydantic import JsonValue

    from aid.backends.base import Backend, TurnReader
    from aid.protocol import HistoryItem, SessionEvent, SessionTool
    from aid.spec import AgentSpec

log = structlog.get_logger(__name__)


def main(
    endpoint: str,
    trust_pem: str,
    server_key: str,
    public_key: str,
    secret_key: str,
    spec_json: str,
    state_dir: str,
    hook_endpoint: str,
) -> None:
    spec = AgentSpecAdapter.validate_json(spec_json)
    if isinstance(spec, NativeSpec):
        sys.path[:0] = spec.python_path
    keys = Keypair(public=public_key, secret=secret_key)
    anyio.run(serve, endpoint, trust_pem, server_key, keys, spec, anyio.Path(state_dir), hook_endpoint)


async def serve(
    endpoint: str,
    trust_pem: str,
    server_key: str,
    keys: Keypair,
    spec: AgentSpec,
    state_dir: anyio.Path,
    hook_endpoint: str,
) -> None:
    await state_dir.mkdir(parents=True, exist_ok=True)
    ctx = zmq.asyncio.Context()
    sock = ctx.socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 1000)
    connect_curve(sock, endpoint, server_key, keys, trust_pem)
    # The session's own socket for `aid/usertee.py`, bound before the backend starts, so its programs find it.
    # No CURVE: same local-trust domain as control.sock.
    await anyio.to_thread.run_sync(Path(hook_endpoint.removeprefix("ipc://")).unlink, True)
    hook_sock = ctx.socket(zmq.ROUTER)
    hook_sock.setsockopt(zmq.LINGER, 1000)
    hook_sock.bind(hook_endpoint)
    try:
        async with AsyncExitStack() as stack:
            try:
                backend = await stack.enter_async_context(open_backend(spec, state_dir))
            except Exception as error:
                log.exception("backend_start_failed")
                await sock.send(encode(StartFailed(message=describe(error))))
                raise
            tg = await stack.enter_async_context(anyio.create_task_group())
            worker = _Worker(sock, backend, tg)
            worker.reported = backend.session_tools() if isinstance(backend, ToolPolicyBackend) else []
            await worker.send(
                Hello(
                    started=backend.started(),
                    tools=worker.reported,
                    steers=isinstance(backend, SteerBackend),
                    sets_model=isinstance(backend, ModelBackend),
                )
            )
            tg.start_soon(worker.serve_usertee, hook_sock)
            if isinstance(backend, WatchBackend):
                tg.start_soon(worker.watch, backend)
            if isinstance(backend, ChannelBackend):
                tg.start_soon(worker.channels, backend)
            await worker.serve()
    finally:
        hook_sock.close()
        sock.close()
        ctx.term()


def usertee_text(data: bytes) -> str | None:
    """The text of a `usertee` frame (`aid/usertee.py`), or None for any other frame. Its op is local to this
    socket, never a daemon request."""
    message: JsonValue = json.loads(data)
    if not isinstance(message, dict):
        return None
    text = message.get("text")
    return text if message.get("op") == "usertee" and isinstance(text, str) else None


def describe(error: BaseException) -> str:
    """One line per underlying error. A task group's own message says only how many there were."""
    if isinstance(error, BaseExceptionGroup):
        inner: tuple[BaseException, ...] = cast(BaseExceptionGroup[BaseException], error).exceptions
        return "; ".join(describe(e) for e in inner)
    return f"{type(error).__name__}: {error}"


class _Worker:
    def __init__(self, sock: zmq.asyncio.Socket, backend: Backend, tg: TaskGroup) -> None:
        self._sock = sock
        self._backend = backend
        self._tg = tg
        self._send_lock = anyio.Lock()
        self._busy = False
        self._turn: str | None = None
        self._wakes: list[tuple[str | None, Callable[[], bool], TurnReader]] = []
        """Turns the engine started while one ran: opened as it ends, unless a prompt took them."""
        self.reported: list[SessionTool] = []
        """The tools the daemon last heard of, in Hello or ToolsReported."""
        if isinstance(backend, CompactionBackend):
            backend.compacted = self._compacted
        if isinstance(backend, WakingBackend):
            backend.woke = self._woke

    async def channels(self, backend: ChannelBackend) -> None:
        """The session's channel messages, for the worker's life. A failure here must not take the worker."""

        async def deliver(server: str, text: str) -> None:
            await self.send(ChannelMessage(server=server, text=text))

        try:
            await backend.channels(deliver)
        except Exception:
            log.exception("channels_failed")

    async def _compacted(self, detail: str, digest: str) -> None:
        await self.record(uuid.uuid4().hex, Lifecycle(event="compacted", detail=detail, summary=digest))

    async def serve_usertee(self, sock: zmq.asyncio.Socket) -> None:
        """Pass `aid/usertee.py`'s output on to the daemon, answering nothing. A bad frame never kills the loop:
        usertee fails open, and a dead loop would drop every later chunk silently."""
        while True:
            try:
                *_, data = await sock.recv_multipart()
                if (text := usertee_text(data)) is not None:
                    await self.send(Live(text=text))
            except Exception:
                log.exception("usertee_frame_dropped")

    async def send(
        self,
        reply: Hello | ToolsReported | Event | Done | Failure | Observed | Notify | Woke | Live | ChannelMessage,
    ) -> None:
        async with self._send_lock:
            await self._sock.send(encode(reply))

    async def notify(self, task_id: str, text: str) -> None:
        await self.send(Notify(task_id=task_id, text=text))

    async def record(self, turn: str, item: HistoryItem) -> None:
        await self.send(Observed(turn=turn, item=item))

    async def watch(self, backend: WatchBackend) -> None:
        """The session's watch loop, for the worker's life. A failure here must not take the worker."""
        try:
            await backend.watch(self.notify)
        except Exception:
            log.exception("watch_failed")

    async def serve(self) -> None:
        while True:
            request = decode_request(await self._sock.recv())
            match request:
                case Prompt():
                    if self._busy:
                        await self.send(Failure(id=request.id, code="busy", message="a prompt is already running"))
                    else:
                        self._busy = True
                        self._turn = request.id
                        self._tg.start_soon(self._prompt, request)
                case Cancel():
                    if request.turn is not None and request.turn != self._turn:
                        await self.send(
                            Failure(id=request.id, code="stale_turn", message="the reviewed turn is no longer running")
                        )
                        continue
                    await self._backend.cancel()
                    await self.send(Done(id=request.id))
                case Steer():
                    self._tg.start_soon(self._steer, request)
                case CompactSession():
                    if self._busy:
                        await self.send(Failure(id=request.id, code="busy", message="a prompt is running"))
                    else:
                        self._busy = True
                        self._tg.start_soon(self._compact, request)
                case AnswerPermission():
                    if isinstance(self._backend, PermissionBackend) and self._backend.answer_permission(request):
                        await self.send(Done(id=request.id))
                    else:
                        await self.send(
                            Failure(id=request.id, code="no_pending", message="no such permission request waits")
                        )
                case SetPermissions():
                    # The daemon saved them in the spec first: a backend without tool policies takes them at
                    # its next start, if ever.
                    if isinstance(self._backend, ToolPolicyBackend):
                        self._backend.set_permissions(request.default, request.tools)
                    await self.send(Done(id=request.id))
                case SetModel():
                    # The daemon sends it only to a backend whose Hello said it changes models live.
                    if isinstance(self._backend, ModelBackend):
                        self._backend.set_model(request.model)
                    await self.send(Done(id=request.id))
                case SetPlan():
                    # Saved in the spec first: a backend without plans never sees one (the daemon refuses it).
                    if isinstance(self._backend, PlanBackend):
                        self._backend.set_plan(request.plan)
                    await self.send(Done(id=request.id))
                case Rewind(anchor=str(anchor)) if isinstance(self._backend, RewindBackend):
                    try:
                        await self._backend.rewind(anchor)
                    except AidError as error:
                        await self.send(Failure(id=request.id, code=error.code, message=error.message))
                    else:
                        await self.send(Done(id=request.id))
                case Rewind():
                    await self.send(Failure(id=request.id, code="unsupported", message="this engine cannot rewind"))
                case GetMcpStatus() | ReconnectMcp() if isinstance(self._backend, McpBackend):
                    # A task: Claude may take up to its control timeout, and the loop must go on reading.
                    self._tg.start_soon(self._mcp, self._backend, request)
                case StopSession():
                    await self._backend.cancel()
                    await self.send(Done(id=request.id))
                    self._tg.cancel_scope.cancel()
                    return
                case _:
                    await self.send(Failure(id=request.id, code="unsupported", message=f"worker cannot {request.op}"))

    async def _mcp(self, backend: McpBackend, request: GetMcpStatus | ReconnectMcp) -> None:
        try:
            match request:
                case GetMcpStatus():
                    data = (await backend.mcp_status()).model_dump(mode="json")
                case ReconnectMcp(server=server):
                    await backend.mcp_reconnect(server)
                    data = None
        except AidError as error:
            await self.send(Failure(id=request.id, code=error.code, message=error.message))
        else:
            await self.send(Done(id=request.id, data=data))

    async def _steer(self, request: Steer) -> None:
        """Done only when the engine took the text; every refusal leaves the messages to the turn's end."""
        taken = False
        if request.turn == self._turn and isinstance(self._backend, SteerBackend):
            try:
                taken = await self._backend.steer(request.text)
            except Exception:
                log.exception("steer_failed")
        if taken:
            await self.send(Done(id=request.id))
        else:
            await self.send(Failure(id=request.id, code="not_steered", message="the running turn took no messages"))

    async def _compact(self, request: CompactSession) -> None:
        try:
            if not isinstance(self._backend, CompactionBackend):
                await self.send(
                    Failure(id=request.id, code="unsupported", message="this session cannot compact itself")
                )
                return
            digest = await self._backend.compact(request.instructions)
            await self.record(uuid.uuid4().hex, Lifecycle(event="compacted", detail="manual", summary=digest))
            await self.send(Done(id=request.id, data=digest))
        except Exception as error:
            log.exception("compact_failed", id=request.id)
            await self.send(Failure(id=request.id, code="compact_failed", message=f"{type(error).__name__}: {error}"))
        finally:
            self._busy = False
        await self._freed()

    async def _woke(self, detail: str | None, claim: Callable[[], bool], read: TurnReader) -> None:
        self._wakes.append((detail, claim, read))
        await self._open_wakes()

    async def _open_wakes(self) -> None:
        """Open the first engine-started turn no prompt took, unless a turn runs: its end calls this again. No
        await between a turn's end and this: a prompt arriving between them would find the worker idle."""
        while self._wakes and not self._busy:
            detail, claim, read = self._wakes.pop(0)
            if not claim():
                continue
            turn = uuid.uuid4().hex
            self._busy = True
            self._turn = turn
            try:
                await self.send(Woke(turn=turn, detail=detail))
            except BaseException:
                self._turn = None
                self._busy = False
                raise
            self._tg.start_soon(self._run, turn, read)

    async def _prompt(self, request: Prompt) -> None:
        await self._run(request.id, lambda emit: self._backend.prompt(request.text, emit, decoded(request.attachments)))

    async def _run(self, turn: str, read: TurnReader) -> None:
        """One turn, a prompt's or the engine's own: its events, then Done or Failure under `turn`."""

        async def emit(event: SessionEvent) -> None:
            await self.send(Event(id=turn, event=event))

        try:
            output = await read(emit)
        except Exception as error:
            log.exception("prompt_failed", id=turn)
            await self._report_tools()
            if isinstance(error, AidError):
                failure = Failure(id=turn, code=error.code, message=error.message)
            else:
                failure = Failure(id=turn, code="agent_error", message=f"{type(error).__name__}: {error}")
            await self.send(failure)
        else:
            await emit(output)
            await self._report_tools()
            await self.send(Done(id=turn))
        finally:
            self._turn = None
            self._busy = False
        await self._freed()

    async def _freed(self) -> None:
        """The worker is free again: open what the engine started meanwhile."""
        if self._wakes:
            try:
                await self._open_wakes()
            except Exception:
                log.exception("wake_unopened")

    async def _report_tools(self) -> None:
        """Before the prompt's reply, so its caller reads them in the status: a backend can learn its tools in a
        prompt (claude-sdk's `system init`)."""
        if isinstance(self._backend, ToolPolicyBackend) and (tools := self._backend.session_tools()) != self.reported:
            self.reported = tools
            await self.send(ToolsReported(tools=tools))
