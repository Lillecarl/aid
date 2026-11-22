from __future__ import annotations

from typing import TYPE_CHECKING

import anyio
import pytest

from aid.history import HistoryLog
from aid.inbox import Inbox
from aid.protocol import AidError, Delivery, MessageEntry, TurnError, Withdrawn

if TYPE_CHECKING:
    from pathlib import Path


async def test_restore_keeps_pending_messages_and_their_order(tmp_path: Path) -> None:
    history = HistoryLog(anyio.Path(tmp_path / "history.jsonl"))
    path = anyio.Path(tmp_path / "inbox.json")
    inbox = Inbox(path, history)
    await inbox.initialize()
    first = MessageEntry(sender="sender", text="first")
    second = MessageEntry(sender=None, text="second")
    await inbox.accept(first, "m1")
    await inbox.accept(second, "m2")
    restored = Inbox(path, history)
    assert await restored.restore() is None
    assert len(restored) == 2
    assert await restored.claim("wake") == [first, second]
    await restored.finish("wake")
    again = Inbox(path, history)
    assert await again.restore() is None
    assert len(again) == 0


async def test_interrupted_dispatch_is_reported_without_replay(tmp_path: Path) -> None:
    history = HistoryLog(anyio.Path(tmp_path / "history.jsonl"))
    path = anyio.Path(tmp_path / "inbox.json")
    inbox = Inbox(path, history)
    await inbox.initialize()
    first = MessageEntry(sender="sender", text="possible effects")
    second = MessageEntry(sender=None, text="still pending")
    await inbox.accept(first, "m1")
    assert await inbox.claim("interrupted") == [first]
    await inbox.accept(second, "m2")
    restored = Inbox(path, history)
    assert "interrupted" in (await restored.restore() or "")
    assert await restored.claim("next") == [second]
    await restored.finish("next")
    entries = await history.entries()
    assert entries[-1].turn == "interrupted"
    assert isinstance(entries[-1].item, TurnError)
    assert entries[-1].item.code == "delivery_uncertain"
    again = Inbox(path, history)
    assert await again.restore() is None
    assert len(again) == 0
    assert len(await history.entries()) == len(entries)


async def test_stale_completion_does_not_close_a_new_dispatch(tmp_path: Path) -> None:
    history = HistoryLog(anyio.Path(tmp_path / "history.jsonl"))
    path = anyio.Path(tmp_path / "inbox.json")
    inbox = Inbox(path, history)
    await inbox.initialize()
    await inbox.accept(MessageEntry(sender=None, text="first"), "m1")
    await inbox.claim("first")
    await inbox.finish("first")
    await inbox.accept(MessageEntry(sender=None, text="second"), "m2")
    await inbox.claim("second")
    await inbox.finish("first")
    assert "second" in (await Inbox(path, history).restore() or "")


async def test_rejected_dispatch_returns_batch_ahead_of_new_messages(tmp_path: Path) -> None:
    history = HistoryLog(anyio.Path(tmp_path / "history.jsonl"))
    path = anyio.Path(tmp_path / "inbox.json")
    inbox = Inbox(path, history)
    await inbox.initialize()
    first = MessageEntry(sender=None, text="rejected")
    second = MessageEntry(sender=None, text="new")
    await inbox.accept(first, "m1")
    await inbox.claim("rejected")
    await inbox.accept(second, "m2")
    await inbox.release("stale")
    assert len(inbox) == 1
    await inbox.release("rejected")
    assert len(inbox) == 2
    restored = Inbox(path, history)
    assert await restored.restore() is None
    assert await restored.claim("retry") == [first, second]


async def test_migration_does_not_replay_historical_messages(tmp_path: Path) -> None:
    history = HistoryLog(anyio.Path(tmp_path / "history.jsonl"))
    await history.append(MessageEntry(sender=None, text="historical effects"), "old")
    inbox = Inbox(anyio.Path(tmp_path / "inbox.json"), history)
    assert await inbox.restore() is None
    assert len(inbox) == 0
    new = MessageEntry(sender=None, text="new work")
    await inbox.accept(new, "new")
    assert await inbox.claim("wake") == [new]


async def test_initialization_preserves_an_early_dispatch(tmp_path: Path) -> None:
    history = HistoryLog(anyio.Path(tmp_path / "history.jsonl"))
    path = anyio.Path(tmp_path / "inbox.json")
    inbox = Inbox(path, history)
    await inbox.accept(MessageEntry(sender=None, text="early message"), "m1")
    await inbox.claim("early")
    await inbox.initialize()
    await inbox.finish("early")
    restored = Inbox(path, history)
    assert await restored.restore() is None
    assert len(restored) == 0


async def test_a_turn_takes_interrupts_past_messages_waiting_for_its_end(tmp_path: Path) -> None:
    history = HistoryLog(anyio.Path(tmp_path / "history.jsonl"))
    path = anyio.Path(tmp_path / "inbox.json")
    inbox = Inbox(path, history)
    await inbox.initialize()
    waiting = MessageEntry(sender="a", text="later", delivery=Delivery.WAIT_FOR_TURN)
    urgent = MessageEntry(sender="b", text="now")
    await inbox.accept(waiting, "m1")
    await inbox.accept(urgent, "m2")
    assert inbox.ready(interrupts_only=True)
    assert await inbox.claim("turn", interrupts_only=True) == [urgent]
    await inbox.finish("turn")
    assert not inbox.ready(interrupts_only=True)
    # A restart neither replays the interrupt nor drops the waiting message.
    restored = Inbox(path, history)
    assert await restored.restore() is None
    assert await restored.claim("wake") == [waiting]
    await restored.finish("wake")
    again = Inbox(path, history)
    assert await again.restore() is None
    assert len(again) == 0


async def test_a_withdrawn_message_stays_gone_after_a_restart(tmp_path: Path) -> None:
    history = HistoryLog(anyio.Path(tmp_path / "history.jsonl"))
    path = anyio.Path(tmp_path / "inbox.json")
    inbox = Inbox(path, history)
    await inbox.initialize()
    taken_back = MessageEntry(sender=None, text="never mind", delivery=Delivery.WAIT_FOR_TURN)
    kept = MessageEntry(sender=None, text="do this", delivery=Delivery.WAIT_FOR_TURN)
    await inbox.accept(taken_back, "m1")
    await inbox.accept(kept, "m2")
    [first, second] = inbox.queued()
    await inbox.withdraw(first.seq, "w")
    assert [q.seq for q in inbox.queued()] == [second.seq]
    entries = await history.entries()
    assert entries[-1].item == Withdrawn(seq=first.seq)
    restored = Inbox(path, history)
    assert await restored.restore() is None
    assert await restored.claim("wake") == [kept]


async def test_only_a_persons_unread_message_can_be_withdrawn(tmp_path: Path) -> None:
    history = HistoryLog(anyio.Path(tmp_path / "history.jsonl"))
    inbox = Inbox(anyio.Path(tmp_path / "inbox.json"), history)
    await inbox.initialize()
    await inbox.accept(MessageEntry(sender="fork", text="relay"), "m1")
    await inbox.accept(MessageEntry(sender=None, text="read soon"), "m2")
    [relay, mine] = inbox.queued()
    with pytest.raises(AidError) as refused:
        await inbox.withdraw(relay.seq, "w")
    assert refused.value.code == "forbidden"
    await inbox.claim("turn")
    with pytest.raises(AidError) as read:
        await inbox.withdraw(mine.seq, "w")
    assert read.value.code == "not_queued"


async def test_a_withdrawal_during_a_dispatch_survives_its_release(tmp_path: Path) -> None:
    """`release` returns to the checkpoint before the claim; the withdrawn seq must be in that one too."""
    history = HistoryLog(anyio.Path(tmp_path / "history.jsonl"))
    path = anyio.Path(tmp_path / "inbox.json")
    inbox = Inbox(path, history)
    await inbox.initialize()
    urgent = MessageEntry(sender=None, text="now")
    waiting = MessageEntry(sender=None, text="later", delivery=Delivery.WAIT_FOR_TURN)
    await inbox.accept(waiting, "m1")
    await inbox.accept(urgent, "m2")
    assert await inbox.claim("turn", interrupts_only=True) == [urgent]
    [left] = inbox.queued()
    await inbox.withdraw(left.seq, "w")
    await inbox.release("turn")
    assert [q.text for q in inbox.queued()] == ["now"]
    restored = Inbox(path, history)
    assert await restored.restore() is None
    assert await restored.claim("wake") == [urgent]


async def test_a_rejected_interrupt_returns_in_order(tmp_path: Path) -> None:
    history = HistoryLog(anyio.Path(tmp_path / "history.jsonl"))
    path = anyio.Path(tmp_path / "inbox.json")
    inbox = Inbox(path, history)
    await inbox.initialize()
    waiting = MessageEntry(sender="a", text="later", delivery=Delivery.WAIT_FOR_TURN)
    urgent = MessageEntry(sender="b", text="now")
    await inbox.accept(waiting, "m1")
    await inbox.accept(urgent, "m2")
    await inbox.claim("turn", interrupts_only=True)
    await inbox.release("turn")
    restored = Inbox(path, history)
    assert await restored.restore() is None
    assert await restored.claim("wake") == [waiting, urgent]
