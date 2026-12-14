"""The worker's own socket for `aid/usertee.py`: chunks go on to the daemon as `Live`, and a bad frame is dropped."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import anyio
import zmq.asyncio

from aid.protocol import Live, decode_reply
from aid.worker import _Worker  # pyright: ignore[reportPrivateUsage] -- the worker's serve loop is the unit under test

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from aid.backends.base import Emit
    from aid.protocol import Output, Started


class _PlainBackend:
    def started(self) -> Started:
        raise AssertionError("unreachable")

    async def prompt(self, text: str, emit: Emit, attachments: Sequence[bytes] = ()) -> Output:
        raise AssertionError("unreachable")

    async def cancel(self) -> None:
        raise AssertionError("unreachable")


async def test_usertee_survives_a_bad_frame_and_passes_text_on(tmp_path: Path) -> None:
    ctx = zmq.asyncio.Context()
    router = ctx.socket(zmq.ROUTER)
    router.setsockopt(zmq.LINGER, 0)
    router.bind(f"ipc://{tmp_path / 'usertee.sock'}")
    daemon, worker_side = ctx.socket(zmq.PAIR), ctx.socket(zmq.PAIR)
    daemon.bind(f"inproc://{tmp_path.name}")
    worker_side.connect(f"inproc://{tmp_path.name}")
    tee = ctx.socket(zmq.DEALER)
    tee.setsockopt(zmq.LINGER, 0)
    tee.connect(f"ipc://{tmp_path / 'usertee.sock'}")
    reply = None
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(_Worker(worker_side, _PlainBackend(), tg).serve_usertee, router)
            await tee.send(b"not json")
            await tee.send(json.dumps({"op": "other", "text": "ignored"}).encode())
            await tee.send(json.dumps({"op": "usertee", "text": "seen"}).encode())
            with anyio.fail_after(5):
                reply = decode_reply(await daemon.recv())
            tg.cancel_scope.cancel()
    finally:
        for sock in (tee, daemon, worker_side, router):
            sock.close()
        ctx.term()
    assert reply == Live(text="seen")
