"""A spec's backend. Each engine's module is imported when a session runs it: a worker is a process per session, and the
ACP and MCP libraries cost it a second and tens of MiB (#105)."""

# ruff: noqa: PLC0415

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from aid.spec import AcpSpec, ClaudeSdkSpec, NativeSpec

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    import anyio

    from aid.backends.base import Backend
    from aid.spec import AgentSpec


@asynccontextmanager
async def open_backend(spec: AgentSpec, state_dir: anyio.Path) -> AsyncGenerator[Backend]:
    match spec:
        case AcpSpec():
            from aid.backends.acp import open_acp

            async with open_acp(spec, state_dir) as backend:
                yield backend
        case NativeSpec():
            from aid.backends.native import open_native

            async with open_native(spec, state_dir) as backend:
                yield backend
        case ClaudeSdkSpec():
            from aid.backends.claude_sdk import open_sdk

            async with open_sdk(spec, state_dir) as backend:
                yield backend
