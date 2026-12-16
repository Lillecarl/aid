"""Agents, instruction providers and model providers offered to aid by code: subclasses of `AgentDefinition`,
`InstructionsProvider` and `ModelProvider` in plugin packages (`aid.discovery`).

    import aid
    from aid_agent.agent import Agent

    class DeepSeek(aid.AgentDefinition):
        \"\"\"Concise answers from DeepSeek.\"\"\"

        def build(self) -> Agent:
            return Agent("deepseek/deepseek-flash")

Each concrete subclass a plugin defines is an agent (or provider), named after its class in snake case unless it
sets `name`.
"""

from __future__ import annotations

import inspect
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel, ConfigDict

from aid.protocol import AidError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic import JsonValue

    from aid.protocol import ModelEntry
    from aid_agent.agent import Agent
    from aid_agent.model import Transport
    from aid_models.decisions import Decider
    from aid_models.embedding import Embedder
    from aid_models.rerank import Reranker


class AgentDefinition(ABC):
    """The interface: subclass it, give it a docstring, and return a native agent from `build`."""

    name: ClassVar[str] = ""
    """The name sessions use. Empty means the class name in snake case."""
    instruction_providers: ClassVar[tuple[str, ...] | None] = None
    """The instruction providers composed for this agent's sessions, in order; empty for none, None for every one
    the plugins path offers. A spec's `instruction_providers` overrides it."""
    fresh_turns: ClassVar[bool] = False
    """Each native turn starts from the instructions alone: the engine keeps no earlier turn, so every turn shares
    one cached prefix. The daemon's transcript still records them all."""

    @classmethod
    def agent_name(cls) -> str:
        return cls.name or re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", cls.__name__).lower()

    @classmethod
    def description(cls) -> str:
        # `cls.__doc__`, not inspect.getdoc: that falls back to this base class's docstring.
        doc = cls.__doc__ or ""
        return inspect.cleandoc(doc).split("\n\n")[0].replace("\n", " ") if doc else ""

    @abstractmethod
    def build(self) -> Agent:
        """Make the agent. Runs once per session worker, in that worker."""


class Instruction(BaseModel):
    """One named piece of session instructions: `compose` prints each under its name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    text: str


class InstructionsContext(BaseModel):
    """What a provider loads for: the session's directory, its name, and the tools it is offered."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cwd: Path
    session_name: str
    tools: frozenset[str] | None = None
    """The names of the tools the session's model is offered, after its tool ceiling (Lillecarl/aid#50); None when
    unknown. A provider that points at a tool says nothing when it is withheld."""


class InstructionsProvider(ABC):
    """The interface: subclass it, and return the session's instructions from `load`."""

    name: ClassVar[str] = ""
    """The name specs select. Empty means the class name in snake case."""

    @classmethod
    def provider_name(cls) -> str:
        return cls.name or re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", cls.__name__).lower()

    @classmethod
    def description(cls) -> str:
        # `cls.__doc__`, not inspect.getdoc: that falls back to this base class's docstring.
        doc = cls.__doc__ or ""
        return inspect.cleandoc(doc).split("\n\n")[0].replace("\n", " ") if doc else ""

    @abstractmethod
    def load(self, context: InstructionsContext) -> list[Instruction]:
        """Load the instructions for `context`."""


class ModelProvider(ABC):
    """The interface: subclass it, give it a docstring, and return a transport from `transport`. Resolution and
    lifecycle: `aid.providers`."""

    name: ClassVar[str] = ""
    """The prefix it serves (`deepseek` for `deepseek/deepseek-flash`). Empty means the class name in snake case."""
    key_env: ClassVar[str | None] = None
    """The variable its key comes from, for listings to say whether it is set."""
    catalog_id: ClassVar[str | None] = None
    """models.dev's id for it, for model details and prices. None: the same as its name."""

    def __init__(self, session: str | None = None) -> None:
        self.session = session
        """The aid session the transport serves, for a provider that routes or caches by conversation; None when
        it lists models."""

    @classmethod
    def catalog_name(cls) -> str:
        return cls.catalog_id or cls.provider_name()

    @classmethod
    def provider_name(cls) -> str:
        return cls.name or re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", cls.__name__).lower()

    @classmethod
    def description(cls) -> str:
        # `cls.__doc__`, not inspect.getdoc: that falls back to this base class's docstring.
        doc = cls.__doc__ or ""
        return inspect.cleandoc(doc).split("\n\n")[0].replace("\n", " ") if doc else ""

    @abstractmethod
    async def transport(self, model: str) -> Transport:
        """The transport for `model`, the name after the prefix. Its `model_name` is the whole
        `provider/model`, which pricing and the history record."""

    async def fetch_models(self) -> list[ModelEntry]:
        """The provider's own model list, from its API. aid fills what an entry leaves None from models.dev,
        caches the list a day, and keeps the cached copy (else models.dev's list) when this raises. Empty:
        models.dev's list stands alone."""
        return []

    async def embedder(self, model: str, dimensions: int | None, settings: Mapping[str, JsonValue]) -> Embedder:
        """The embedder for `model`, the name after the prefix (`aid_models.embedding`). Unless overridden: none."""
        raise AidError("no_embeddings", f"{self.provider_name()}/ serves no embeddings")

    async def reranker(self, model: str, settings: Mapping[str, JsonValue]) -> Reranker:
        """The reranker for `model`, the name after the prefix (`aid_models.rerank`). Unless overridden: none."""
        raise AidError("no_reranker", f"{self.provider_name()}/ serves no rerankers")

    async def decider(self, model: str, settings: Mapping[str, JsonValue]) -> Decider:
        """The decision model `model`, the name after the prefix (`aid_models.decisions`). Unless overridden: none."""
        raise AidError("no_decider", f"{self.provider_name()}/ serves no decision models")
