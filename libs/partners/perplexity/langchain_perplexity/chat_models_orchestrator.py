"""Perplexity Orchestrator API chat model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

import openai
from langchain_core.utils import secret_from_env
from langchain_openai.chat_models.base import BaseChatOpenAI
from pydantic import ConfigDict, Field, SecretStr, model_validator

from langchain_perplexity._version import __version__
from langchain_perplexity.chat_models import _get_default_model_profile

if TYPE_CHECKING:
    from langchain_core.language_models import ModelProfile
    from langchain_core.language_models.chat_models import (
        LangSmithParams,
        LanguageModelInput,
    )

DEFAULT_API_BASE = "https://api.perplexity.ai/orchestrator/v1"
DEFAULT_MODEL = "perplexity/glm-5.3"

_RESPONSES_ONLY_PAYLOAD_KEYS = (
    "context_management",
    "include",
    "previous_response_id",
    "reasoning",
    "text",
    "truncation",
    "use_responses_api",
)


class ChatPerplexityOrchestrator(BaseChatOpenAI):  # type: ignore[override]
    """Chat model for the Perplexity Orchestrator API.

    The Orchestrator API gives you direct access to models from many providers
    through one Perplexity API key, in the OpenAI Chat Completions format. Name
    any model from the model list by its full ID, such as `perplexity/glm-5.3`.
    See https://docs.perplexity.ai/docs/orchestrator/models for the list.

    Use this class when you bring your own prompts and tools. For web-grounded
    answers with citations, use `ChatPerplexity`.

    Setup:
        Set the `PPLX_API_KEY` environment variable to your Perplexity API key.
        `PERPLEXITY_API_KEY` also works.

        ```bash
        export PPLX_API_KEY=your_api_key
        ```

    Key init args - completion params:
        model:
            Full model ID from the Orchestrator model list.
        temperature:
            Sampling temperature.
        max_tokens:
            Maximum number of tokens to generate. Reasoning tokens count toward
            this limit.
        reasoning_effort:
            Reasoning effort, from `"none"` to `"max"`. GLM models reason by
            default.

    Key init args - client params:
        api_key:
            Perplexity API key. Read from `PPLX_API_KEY` or `PERPLEXITY_API_KEY`
            if you do not pass it.
        base_url:
            Base URL for requests.
        timeout:
            Timeout for requests.
        max_retries:
            Maximum number of retries.

    Instantiate:
        ```python
        from langchain_perplexity import ChatPerplexityOrchestrator

        model = ChatPerplexityOrchestrator(model="perplexity/glm-5.3")
        ```

    Invoke:
        ```python
        messages = [
            ("system", "You are a helpful assistant."),
            ("user", "Explain the CAP theorem in two sentences."),
        ]
        model.invoke(messages)
        ```

    Stream:
        ```python
        for chunk in model.stream(messages):
            print(chunk.text, end="")
        ```

    Tool calling:
        ```python
        from pydantic import BaseModel, Field


        class GetWeather(BaseModel):
            '''Get the current weather in a given location.'''

            location: str = Field(..., description="The city, e.g. Paris")


        model_with_tools = model.bind_tools([GetWeather])
        ai_msg = model_with_tools.invoke("What is the weather in Paris?")
        ai_msg.tool_calls
        ```

    Structured output:
        ```python
        class Joke(BaseModel):
            '''A joke to tell the user.'''

            setup: str = Field(description="The setup of the joke")
            punchline: str = Field(description="The punchline of the joke")


        structured_model = model.with_structured_output(Joke)
        structured_model.invoke("Tell me a joke about cats.")
        ```

    Token usage:
        ```python
        ai_msg = model.invoke(messages)
        ai_msg.usage_metadata
        ```

    This class always uses Chat Completions. Options that exist only on the
    OpenAI Responses API, such as `use_responses_api=True` or `reasoning`, raise
    `ValueError`. Use `reasoning_effort` to set the reasoning effort.
    """

    model_name: str = Field(default=DEFAULT_MODEL, alias="model")
    """Full model ID from the Orchestrator model list."""

    pplx_api_key: SecretStr | None = Field(
        alias="api_key",
        default_factory=secret_from_env(
            ["PPLX_API_KEY", "PERPLEXITY_API_KEY"], default=None
        ),
    )
    """Perplexity API key.

    Read from `PPLX_API_KEY` or `PERPLEXITY_API_KEY` if you do not pass it.
    """

    pplx_api_base: str = Field(alias="base_url", default=DEFAULT_API_BASE)
    """Base URL for API requests."""

    openai_api_key: SecretStr | None = None

    openai_api_base: str | None = None

    model_config = ConfigDict(populate_by_name=True)

    @property
    def lc_secrets(self) -> dict[str, str]:
        """A map of constructor argument names to secret IDs."""
        return {"pplx_api_key": "PPLX_API_KEY"}

    @property
    def _llm_type(self) -> str:
        """Return type of chat model."""
        return "perplexity-orchestrator-chat"

    def _get_ls_params(
        self,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LangSmithParams:
        """Get the parameters used to invoke the model."""
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "perplexity"
        return params

    @model_validator(mode="after")
    def _set_perplexity_orchestrator_version(self) -> Self:
        """Set package version in metadata.

        Named uniquely so it does not replace a validator on `BaseChatOpenAI`.
        """
        self._add_version("langchain-perplexity", __version__)
        return self

    @model_validator(mode="after")
    def _reject_responses_api_options(self) -> Self:
        """Reject options that only exist on the OpenAI Responses API."""
        if self.use_responses_api:
            msg = (
                "`ChatPerplexityOrchestrator` uses Chat Completions only. "
                "Remove `use_responses_api=True`."
            )
            raise ValueError(msg)
        if self.output_version == "responses/v1":
            msg = (
                "`ChatPerplexityOrchestrator` uses Chat Completions only. "
                "`output_version='responses/v1'` is not supported."
            )
            raise ValueError(msg)
        if self.use_previous_response_id:
            msg = (
                "`ChatPerplexityOrchestrator` uses Chat Completions only. "
                "Remove `use_previous_response_id=True`."
            )
            raise ValueError(msg)
        options = {
            "reasoning": self.reasoning,
            "include": self.include,
            "truncation": self.truncation,
            "context_management": self.context_management,
        }
        unsupported = sorted(name for name, value in options.items() if value)
        if unsupported:
            msg = (
                "`ChatPerplexityOrchestrator` uses Chat Completions only. These "
                f"options exist only on the Responses API: {unsupported}. Use "
                "`reasoning_effort` to set the reasoning effort."
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """Validate client params and build the OpenAI clients."""
        if self.n is not None and self.n < 1:
            msg = "n must be at least 1."
            raise ValueError(msg)
        if self.n is not None and self.n > 1 and self.streaming:
            msg = "n must be 1 when streaming."
            raise ValueError(msg)

        client_params: dict[str, Any] = {
            "api_key": (
                self.pplx_api_key.get_secret_value() if self.pplx_api_key else None
            ),
            "base_url": self.pplx_api_base,
            "timeout": self.request_timeout,
            "default_headers": self.default_headers,
            "default_query": self.default_query,
        }
        if self.max_retries is not None:
            client_params["max_retries"] = self.max_retries

        if client_params["api_key"] is None:
            msg = (
                "Perplexity API key is not set. Pass `api_key` or set the "
                "`PPLX_API_KEY` environment variable."
            )
            raise ValueError(msg)

        if not self.client:
            sync_specific: dict[str, Any] = {"http_client": self.http_client}
            self.root_client = openai.OpenAI(**client_params, **sync_specific)
            self.client = self.root_client.chat.completions
        if not self.async_client:
            async_specific: dict[str, Any] = {"http_client": self.http_async_client}
            self.root_async_client = openai.AsyncOpenAI(
                **client_params, **async_specific
            )
            self.async_client = self.root_async_client.chat.completions

        # The Orchestrator API returns streaming usage when asked for it.
        if self.stream_usage is not False:
            self.stream_usage = True

        return self

    def _use_responses_api(self, payload: dict) -> bool:
        """Always use Chat Completions."""
        return False

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict:
        requested = {**self.model_kwargs, **kwargs}
        unsupported = sorted(set(_RESPONSES_ONLY_PAYLOAD_KEYS).intersection(requested))
        if unsupported:
            msg = (
                "`ChatPerplexityOrchestrator` uses Chat Completions only. These "
                f"options exist only on the Responses API: {unsupported}. Use "
                "`reasoning_effort` to set the reasoning effort."
            )
            raise ValueError(msg)
        return super()._get_request_payload(input_, stop=stop, **kwargs)

    def _resolve_model_profile(self) -> ModelProfile | None:
        return _get_default_model_profile(self.model_name) or None
