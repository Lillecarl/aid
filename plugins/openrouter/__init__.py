"""OpenRouter (`openrouter/` models, named `vendor/model` after the prefix): Chat Completions with OpenRouter's
usage accounting and reasoning field, and decision models over `/decisions`.

The model list is public, prices per token as strings. It says which models are decision models: the chat endpoint
refuses them, their names do not tell, and models.dev lists none (measured 2026-12-28: 54).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, overload

import httpx
from pydantic import BaseModel, Field, JsonValue

import aid
from aid.model_lists import own_models
from aid.protocol import AidError, ModelCost, ModelEntry
from aid_agent.decision import DecisionModel
from aid_agent.model import OpenAIChatModel
from aid_models.decisions import DecisionsClient
from aid_models.embedding import OpenAIEmbedder
from aid_models.rerank import RerankClient
from aid_models.transport import Provider

if TYPE_CHECKING:
    from collections.abc import Mapping

    from aid_agent.attachments import Encoded
    from aid_agent.messages import ModelMessage
    from aid_agent.model import ModelInfo, Transport


KEY_ENV: Final = "OPENROUTER_API_KEY"
PROVIDER: Final = Provider("https://openrouter.ai/api/v1", KEY_ENV, headers={"X-Title": "aid"})
MODELS_URL: Final = "https://openrouter.ai/api/v1/models?output_modalities=text,decisions"
"""Without the query the list leaves decision models out."""
DECISIONS: Final = "decisions"
"""The output modality of a decision model."""
FETCH_TIMEOUT: Final = 10.0
PER: Final = 1_000_000
"""OpenRouter prices per token; aid's per million."""


@overload
def per_million(price: float) -> float: ...
@overload
def per_million(price: None) -> None: ...
def per_million(price: float | None) -> float | None:
    """Rounded: per-token strings times a million leave float noise (0.19999999999999998)."""
    return None if price is None else round(price * PER, 9)


class _Pricing(BaseModel):
    prompt: float | None = None
    completion: float | None = None
    input_cache_read: float | None = None
    input_cache_write: float | None = None


class _TopProvider(BaseModel):
    max_completion_tokens: int | None = None


class _Architecture(BaseModel):
    output_modalities: list[str] = Field(default_factory=list[str])


class _Model(BaseModel):
    id: str
    name: str | None = None
    architecture: _Architecture = Field(default_factory=_Architecture)
    context_length: int | None = None
    pricing: _Pricing = Field(default_factory=_Pricing)
    top_provider: _TopProvider = Field(default_factory=_TopProvider)
    supported_parameters: list[str] | None = None

    def entry(self) -> ModelEntry:
        price = self.pricing
        cost = (
            ModelCost(
                input=per_million(price.prompt),
                output=per_million(price.completion),
                cache_read=per_million(price.input_cache_read),
                cache_write=per_million(price.input_cache_write),
            )
            # Negative: a router model, priced by the model it picks.
            if price.prompt is not None and price.completion is not None and min(price.prompt, price.completion) >= 0
            else None
        )
        parameters = self.supported_parameters
        return ModelEntry(
            id=self.id,
            name=self.name,
            context=self.context_length,
            output=self.top_provider.max_completion_tokens,
            reasoning=None if parameters is None else "reasoning" in parameters,
            tools=None if parameters is None else "tools" in parameters,
            decides=DECISIONS in self.architecture.output_modalities or None,
            cost=cost,
        )


class _Models(BaseModel):
    data: list[_Model] = Field(default_factory=list[_Model])


class OpenRouterChat(OpenAIChatModel):
    """Asks for OpenRouter's usage accounting and replays no reasoning text: OpenRouter takes reasoning back only with
    the `reasoning_details` aid does not keep."""

    replays_reasoning = False

    def native_output(self, schema: JsonValue, tools: bool) -> bool:
        """Beside tools only for Claude and GPT, whose own APIs combine them (measured 2026-12-28); open models run on
        servers that may not, and Gemini repeats its calls (`GoogleModel.native_output`)."""
        vendor, _, model = self._model.lstrip("~").partition("/")
        both = vendor == "anthropic" or (vendor == "openai" and not model.startswith("gpt-oss"))
        return not tools or both

    def _body(
        self, messages: list[ModelMessage], info: ModelInfo, settings: dict[str, JsonValue], attachments: Encoded
    ) -> bytes:
        if info.output_type is not str:
            # Without it OpenRouter may pick a host that ignores the schema. A model no host holds to one is a 404.
            chosen = settings.get("provider")
            settings["provider"] = {"require_parameters": True, **(chosen if isinstance(chosen, dict) else {})}
        return super()._body(messages, info, settings, attachments)

    def request_settings(self, settings: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        kwargs = super().request_settings(settings)
        extra = kwargs.get("extra_body") or {}
        if not isinstance(extra, dict):
            raise AidError("bad_model_settings", f"{self.model_name}: extra_body must be an object")
        kwargs["extra_body"] = {"usage": {"include": True}, **extra}
        return kwargs


class OpenRouter(aid.ModelProvider):
    """OpenRouter, keyed by OPENROUTER_API_KEY."""

    name = "openrouter"
    key_env = KEY_ENV

    async def transport(self, model: str) -> Transport:
        """A decision model as the day's model list names it; without a list everything is a chat model, and OpenRouter's
        refusal names the difference."""
        listed, _ = await own_models(type(self), self.name)
        # A variant (`…:free`) the list leaves out is still its model.
        if any(entry.decides and entry.id in (model, model.partition(":")[0]) for entry in listed):
            return DecisionModel(DecisionsClient(f"{self.name}/{model}", PROVIDER))
        return OpenRouterChat(f"{self.name}/{model}", PROVIDER)

    async def embedder(self, model: str, dimensions: int | None, settings: Mapping[str, JsonValue]) -> OpenAIEmbedder:
        """OpenRouter's `/embeddings`; its usage carries the cost."""
        return OpenAIEmbedder(f"{self.name}/{model}", PROVIDER, dimensions, settings)

    async def reranker(self, model: str, settings: Mapping[str, JsonValue]) -> RerankClient:
        """OpenRouter's `/rerank` (Voyage AI, Cohere); its usage carries the cost."""
        return RerankClient(f"{self.name}/{model}", PROVIDER, settings)

    async def decider(self, model: str, settings: Mapping[str, JsonValue]) -> DecisionsClient:
        """OpenRouter's `/decisions` (TypeSafe's Jev and others); its usage carries the cost."""
        return DecisionsClient(f"{self.name}/{model}", PROVIDER, settings)

    async def fetch_models(self) -> list[ModelEntry]:
        async with httpx.AsyncClient(timeout=FETCH_TIMEOUT) as client:
            response = await client.get(MODELS_URL)
            response.raise_for_status()
        return [model.entry() for model in _Models.model_validate_json(response.content).data]
