"""`python -m aid.mcp_server`: aid's tools and the `@aid.mcptool` functions on the plugins path, as a stdio MCP
server.

Sessions start it as their built-in `aid` MCP server (`aid.mcp.builtin_server`). It imports agent modules, so
it runs as a child of the agent, never in the daemon.
"""

from __future__ import annotations

import sys
from typing import Final

import anyio
from mcp.server.mcpserver import MCPServer

from aid.discovery import discover
from aid.instructions import USERTEE
from aid.plugins import plugins_path

SERVER_NAME: Final = "aid"


def build() -> MCPServer:
    catalog = discover(plugins_path())
    for problem in catalog.problems:
        # stdout carries the protocol.
        print(f"aid.mcp_server: {problem}", file=sys.stderr)
    server = MCPServer(SERVER_NAME, instructions=USERTEE, log_level="WARNING")
    for tool in catalog.tools.values():
        server.add_tool(tool.fn, name=tool.name, description=tool.description)
    return server


async def serve() -> None:
    await build().run_stdio_async()


def main() -> None:
    anyio.run(serve)


if __name__ == "__main__":
    main()
