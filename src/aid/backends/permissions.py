"""Permission requests a backend's agent waits on, until a person answers one from aid (`AnswerPermission`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import anyio

from aid.protocol import PermissionDecider, PermissionDecision, answers_problem
from aid.spec import PermissionMode

if TYPE_CHECKING:
    from aid.protocol import AnswerPermission, PermissionChoice, PermissionRequest, QuestionAnswer


_ALLOW_KINDS = ("allow_once", "allow_always")
_REJECT_KINDS = ("reject_once", "reject_always")


def choose_permission(mode: PermissionMode, options: list[PermissionChoice]) -> str | None:
    """The option a policy picks; None cancels the request. `ask` refuses: it is the answer when nobody does."""
    kinds = _ALLOW_KINDS if mode is PermissionMode.ALLOW else _REJECT_KINDS
    for kind in kinds:
        for option in options:
            if option.kind == kind:
                return option.option_id
    return None


@dataclass
class _Wait:
    request: PermissionRequest
    answered: anyio.Event = field(default_factory=anyio.Event)
    decision: PermissionDecision | None = None


class PermissionWaits:
    def __init__(self) -> None:
        self._waits: dict[str, _Wait] = {}

    async def wait(self, request: PermissionRequest) -> PermissionDecision:
        """The chosen option (None: cancelled) and who chose it. The caller bounds the wait."""
        wait = self._waits[request.request_id] = _Wait(request)
        try:
            await wait.answered.wait()
            if wait.decision is None:
                raise RuntimeError("answered with no decision")
            return wait.decision
        finally:
            del self._waits[request.request_id]

    def settle(
        self,
        request_id: str,
        option_id: str | None,
        by: PermissionDecider,
        plugin: str | None = None,
        text: str | None = None,
        supervisor: str | None = None,
        answers: dict[str, QuestionAnswer] | None = None,
    ) -> bool:
        """False when no such request waits, or the option or answers do not fit it."""
        wait = self._waits.get(request_id)
        if wait is None or wait.answered.is_set():
            return False
        if option_id is not None and option_id not in {o.option_id for o in wait.request.options}:
            return False
        if answers is not None and (option_id is not None or answers_problem(wait.request, answers) is not None):
            return False
        wait.decision = PermissionDecision(
            request_id=request_id,
            option_id=option_id,
            by=by,
            plugin=plugin,
            text=text,
            supervisor=supervisor,
            answers=answers,
        )
        wait.answered.set()
        return True

    def answer(self, answer: AnswerPermission) -> bool:
        """A person's answer, a plugin's when the daemon stamped `plugin`, or the supervision link's supervisor's
        when it stamped `supervisor`: a waiter never claims either."""
        if answer.supervisor is not None:
            by = PermissionDecider.SUPERVISOR
        else:
            by = PermissionDecider.PLUGIN if answer.plugin else PermissionDecider.PERSON
        return self.settle(
            answer.request_id,
            answer.option_id,
            by,
            plugin=answer.plugin if by is PermissionDecider.PLUGIN else None,
            text=answer.text,
            supervisor=answer.supervisor,
            answers=answer.answers,
        )

    def cancel_all(self) -> None:
        for request_id in list(self._waits):
            self.settle(request_id, None, PermissionDecider.CANCEL)
