"""A native session's MCP servers (Lillecarl/aid#91): the worker connects each one, offers its tools as
`mcp__<server>__<tool>`, and hands what a channel server pushes (Claude Code's `notifications/claude/channel`) to
the session as a message. Only workers import this: it pulls in the `mcp` library."""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, cast

import anyio
import httpx2
import structlog
from mcp.client.client import Client
from mcp.client.extension import ClientExtension, NotificationBinding
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp_types import (
    AudioContent,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
)
from mcp_types import Tool as McpTool
from mcp_types.jsonrpc import CONNECTION_CLOSED
from pydantic import BaseModel, ConfigDict, Field

from aid.protocol import AidError, McpServers, McpServerState
from aid.spec import McpHttp, McpServer, McpSse, McpStdio
from aid_agent.agent import ModelRetry, Tool
from aid_agent.attachments import ToolAttachment, checked

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from mcp.client.caching import CacheMode
    from pydantic import JsonValue

log = structlog.get_logger()

CONNECT_TIMEOUT: Final = 30.0
"""Seconds a server has to start, answer the handshake and list its tools; after that the session goes on without
it, the server marked failed."""
PING_TIMEOUT: Final = 5.0
"""Seconds a status read waits for each connected server to list its tools again: a server can die between calls
unnoticed."""
CHANNEL_METHOD: Final = "notifications/claude/channel"
CHANNEL_CAPABILITY: Final = "claude/channel"
"""What a channel server declares under `capabilities.experimental`; Claude Code hears no server without it."""
CHANNEL_TAG: Final = "channel"
CHANNEL_BACKLOG: Final = 100
"""Channel messages kept while the worker cannot take them; past it the newest is dropped, logged."""
_SAFE_META_KEY: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
"""Claude Code's rule: a meta key becomes an attribute name, so anything else could break out of the tag."""


class ChannelEvent(BaseModel):
    """The params of a `notifications/claude/channel` notification."""

    model_config = ConfigDict(extra="ignore")

    content: str
    meta: dict[str, str] = Field(default_factory=dict[str, str])


def channel_text(server: str, event: ChannelEvent) -> str:
    """The event as the agent reads it, as Claude Code wraps it (`wrapChannelMessage`): attributes from `meta`, the
    content inside. The content cannot close the tag early."""
    attrs = "".join(
        f' {key}="{_escape_attr(value)}"' for key, value in event.meta.items() if _SAFE_META_KEY.fullmatch(key)
    )
    body = event.content.replace(f"</{CHANNEL_TAG}", f"<\\/{CHANNEL_TAG}")
    return f'<{CHANNEL_TAG} source="{_escape_attr(server)}"{attrs}>\n{body}\n</{CHANNEL_TAG}>'


def _escape_attr(value: str) -> str:
    return value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def tool_name(server: str, tool: str) -> str:
    """Claude Code's name for a server's tool. Model APIs take `[A-Za-z0-9_-]` in tool names; Claude Code maps the
    rest to `_` too."""
    return f"mcp__{server}__{re.sub(r'[^A-Za-z0-9_-]', '_', tool)}"


def tool_result(result: CallToolResult) -> str | ToolAttachment:
    """A tool's answer for the model: text joined, the first image attached, the rest named. `is_error` goes back
    to the model, as an MCP tool's failure is meant to."""
    texts: list[str] = []
    images: list[bytes] = []
    for block in result.content:
        match block:
            case TextContent():
                texts.append(block.text)
            case ImageContent():
                try:
                    data = base64.b64decode(block.data, validate=True)
                    checked(data)
                    images.append(data)
                except AidError, binascii.Error, ValueError:
                    texts.append(f"[an image ({block.mime_type}) aid cannot read]")
            case EmbeddedResource(resource=TextResourceContents() as resource):
                texts.append(resource.text)
            case EmbeddedResource():
                texts.append(f"[resource {block.resource.uri}: binary, not shown]")
            case ResourceLink():
                texts.append(f"[resource link {block.uri}]")
            case AudioContent():
                texts.append(f"[audio ({block.mime_type}): not shown]")
    if not result.content and result.structured_content is not None:
        texts.append(json.dumps(result.structured_content))
    text = "\n".join(texts)
    if result.is_error:
        raise ModelRetry(text or "the tool failed and said nothing")
    if not images:
        return text
    if len(images) > 1:
        text += f"\n[{len(images) - 1} more images not shown]"
    return ToolAttachment(images[0], text)


class _Channels(ClientExtension):
    identifier = "aid.lillecarl/claude-channel"

    def __init__(self, handler: Callable[[ChannelEvent], Awaitable[None]]) -> None:
        self._handler = handler

    def notifications(self) -> list[NotificationBinding[ChannelEvent]]:
        binding: NotificationBinding[ChannelEvent] = NotificationBinding(
            method=CHANNEL_METHOD, params_type=ChannelEvent, handler=self._handler
        )
        return [binding]


@dataclass
class _Attempt:
    """One connection to a server, from start to end."""

    settled: anyio.Event = field(default_factory=anyio.Event)
    """It connected or failed."""
    scope: anyio.CancelScope = field(default_factory=anyio.CancelScope)


@dataclass
class _Server:
    spec: McpServer
    status: str = "pending"
    error: str | None = None
    tools: list[McpTool] = field(default_factory=list[McpTool])
    client: Client | None = None
    hears: bool = False
    """It declared `claude/channel`, and the spec lets it speak."""
    attempt: _Attempt = field(default_factory=_Attempt)
    again: anyio.Event = field(default_factory=anyio.Event)
    """A person asked for a new connection: `attempt` is a fresh one."""


type ChannelSink = Callable[[str, str], Awaitable[None]]
"""Takes a channel message: the server's name and the text the agent reads."""


class McpConnections:
    """The session's servers, each held by a task of its own: a client's task groups must close in the task that
    opened them."""

    def __init__(self, servers: list[McpServer], *, cwd: str, confine: Callable[[], list[str]]) -> None:
        self._servers = {spec.name: _Server(spec) for spec in servers}
        self._cwd = cwd
        self._confine = confine
        # Messages wait here for the worker: a server may speak before the session has started.
        self._heard, self._hearing = anyio.create_memory_object_stream[tuple[str, str]](CHANNEL_BACKLOG)

    async def channels(self, deliver: ChannelSink) -> None:
        """Hand each channel message to `deliver`, for the worker's life."""
        async for server, text in self._hearing:
            await deliver(server, text)

    @asynccontextmanager
    async def opened(self) -> AsyncGenerator[McpConnections]:
        async with anyio.create_task_group() as tg:
            for server in self._servers.values():
                tg.start_soon(self._hold, server)
            for server in self._servers.values():
                await self._settle(server)
            try:
                yield self
            finally:
                tg.cancel_scope.cancel()

    async def _settle(self, server: _Server) -> bool:
        """Wait out the server's current attempt; whether it connected."""
        attempt = server.attempt
        with anyio.move_on_after(CONNECT_TIMEOUT) as waited:
            await attempt.settled.wait()
        if waited.cancelled_caught:
            attempt.scope.cancel()
            server.status, server.error = "failed", f"no answer in {CONNECT_TIMEOUT:.0f} s"
            log.warning("mcp_server_timeout", server=server.spec.name)
        return server.client is not None

    async def _hold(self, server: _Server) -> None:
        while True:
            attempt = server.attempt
            with attempt.scope:
                try:
                    async with AsyncExitStack() as stack:
                        client = await stack.enter_async_context(self._client(server, stack))
                        server.tools = await _all_tools(client)
                        experimental = client.server_capabilities.experimental or {}
                        server.hears = server.spec.channel and CHANNEL_CAPABILITY in experimental
                        server.client, server.status, server.error = client, "connected", None
                        attempt.settled.set()
                        log.info("mcp_server_connected", server=server.spec.name, tools=len(server.tools))
                        await anyio.sleep_forever()
                except Exception as error:
                    log.warning("mcp_server_failed", server=server.spec.name, error=_describe(error))
                    if attempt is server.attempt:
                        server.status, server.error = "failed", _describe(error)
                finally:
                    if attempt is server.attempt:
                        server.client = None
                    attempt.settled.set()
            await server.again.wait()
            server.again = anyio.Event()

    def _client(self, server: _Server, stack: AsyncExitStack) -> Client:
        extensions = [_Channels(lambda event: self._channel(server, event))] if server.spec.channel else None
        match server.spec:
            case McpStdio(command=command, env=env):
                argv = [*self._confine(), *command]
                params = StdioServerParameters(command=argv[0], args=argv[1:], env={**os.environ, **env}, cwd=self._cwd)
                return Client(stdio_client(params), mode="legacy", extensions=extensions)
            case McpHttp(url=url, headers=headers):
                http = httpx2.AsyncClient(headers=headers)
                stack.push_async_callback(http.aclose)
                # A 2026-07-28 connection has no path for a notification the client did not ask for.
                mode = "legacy" if server.spec.channel else "auto"
                return Client(streamable_http_client(url, http_client=http), mode=mode, extensions=extensions)
            case McpSse():
                raise AidError("unsupported", "aid connects no SSE servers yet")

    async def _channel(self, server: _Server, event: ChannelEvent) -> None:
        if not server.hears:
            log.info("mcp_channel_unheard", server=server.spec.name)
            return
        try:
            self._heard.send_nowait((server.spec.name, channel_text(server.spec.name, event)))
        except anyio.WouldBlock:
            log.warning("mcp_channel_dropped", server=server.spec.name, reason="backlog full")

    def tools(self) -> list[Tool]:
        """Every connected server's tools, as the session offers them: fixed at start. A server that changes its
        list on a reconnect keeps the names it started with until the worker restarts."""
        offered: dict[str, Tool] = {}
        for server in self._servers.values():
            for tool in server.tools:
                name = tool_name(server.spec.name, tool.name)
                if name in offered:
                    log.warning("mcp_tool_name_taken", server=server.spec.name, tool=tool.name, name=name)
                    continue
                offered[name] = self._tool(server, tool, name)
        return list(offered.values())

    def _tool(self, server: _Server, tool: McpTool, name: str) -> Tool:
        async def call(arguments: dict[str, JsonValue]) -> str | ToolAttachment:
            if (client := server.client) is None:
                raise ModelRetry(f"MCP server {server.spec.name} is not connected: {server.error or server.status}")
            try:
                return tool_result(await client.call_tool(tool.name, arguments))
            except MCPError as error:
                if error.error.code == CONNECTION_CLOSED:
                    self._lost(server, client)
                raise

        return Tool(
            call, name=name, description=tool.description or "", parameters=tool.input_schema, errors_to_model=True
        )

    def _lost(self, server: _Server, client: Client) -> None:
        """The server closed its connection (it exited, most often): the attempt ends, failed, until a person asks
        for a new one. Nothing tells aid sooner than a request that finds it gone."""
        if server.client is client:
            server.client, server.status, server.error = None, "failed", "Connection closed"
            server.attempt.scope.cancel()
            log.warning("mcp_server_lost", server=server.spec.name)

    async def status(self) -> McpServers:
        for server in self._servers.values():
            if (client := server.client) is not None:
                try:
                    # Not `ping`: the 2026-07-28 protocol drops it. A fresh listing also shows the tools as they are.
                    with anyio.fail_after(PING_TIMEOUT):
                        server.tools = await _all_tools(client, cache_mode="refresh")
                except MCPError as error:
                    if error.error.code == CONNECTION_CLOSED:
                        self._lost(server, client)
                except TimeoutError:
                    log.warning("mcp_ping_unanswered", server=server.spec.name)
        return McpServers(
            running=True,
            servers=[
                McpServerState(
                    name=name, status=server.status, error=server.error, tools=[tool.name for tool in server.tools]
                )
                for name, server in self._servers.items()
            ],
        )

    async def reconnect(self, name: str) -> None:
        if (server := self._servers.get(name)) is None:
            raise AidError("mcp_failed", f"no MCP server {name!r} in this session")
        ending, server.attempt = server.attempt, _Attempt()
        server.status, server.error = "pending", None
        ending.scope.cancel()
        server.again.set()
        if not await self._settle(server):
            raise AidError("mcp_failed", server.error or "the server did not connect")


async def _all_tools(client: Client, cache_mode: CacheMode = "use") -> list[McpTool]:
    tools: list[McpTool] = []
    cursor: str | None = None
    while True:
        page = await client.list_tools(cursor=cursor, cache_mode=cache_mode)
        tools.extend(page.tools)
        if (cursor := page.next_cursor) is None:
            return tools


def _describe(error: BaseException) -> str:
    if isinstance(error, BaseExceptionGroup):
        inner: tuple[BaseException, ...] = cast(BaseExceptionGroup[BaseException], error).exceptions
        return "; ".join(_describe(one) for one in inner)
    return str(error) or type(error).__name__
