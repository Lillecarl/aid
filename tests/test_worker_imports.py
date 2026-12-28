"""A native worker loads no library for engines and servers its session lacks (#105): each worker is a process."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anyio
import pytest

PLUGINS = Path(__file__).parent.parent / "plugins"
OPEN = """
import json, sys
from pathlib import Path
import anyio
import aid.worker
from aid.backends import open_backend
from aid.spec import NativeSpec

async def main():
    spec = NativeSpec(cwd=sys.argv[1], instructions="x", model="ollama/m", tools=[])
    async with open_backend(spec, anyio.Path(sys.argv[1])):
        print(json.dumps(sorted({name.split(".")[0] for name in sys.modules})))

anyio.run(main)
"""


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_a_plain_native_worker_loads_neither_mcp_nor_acp(tmp_path: Path) -> None:
    result = await anyio.run_process(
        [sys.executable, "-c", OPEN, str(tmp_path)], env={"AID_PLUGINS_DIST": str(PLUGINS)}
    )
    loaded = set(json.loads(result.stdout.splitlines()[-1]))
    assert {"aid", "aid_agent", "openrouter"} <= loaded
    assert loaded & {"mcp", "mcp_types", "acp", "starlette"} == set()
