"""Wrapper around the Perplexity Decisions API."""

from collections.abc import Mapping
from typing import Annotated, Any, Literal, NotRequired, Self

from langchain_core._api import beta
from langchain_core.runnables import RunnableConfig, RunnableSerializable
from langchain_core.utils import secret_from_env
from perplexity import AsyncPerplexity, Perplexity
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SecretStr,
    model_validator,
)
from typing_extensions import TypedDict

DEFAULT_MODEL = "pplx-decider-latest"

_DECISIONS_PATH = "/v1/decisions"
_SUPPORTED_QUESTION_TYPES = ("noul", "choice", "score")


class NoulCriteria(TypedDict, total=False):
    """What counts as yes and what counts as no for a `noul` question."""

    true: JsonValue
    """What a yes answer means."""

    false: JsonValue
    """What a no answer means."""


class NoulQuestion(TypedDict):
    """A yes or no question, or a statement to check.

    Give `instructions`, `criteria`, or both.
    """

    type: Literal["noul"]
    instructions: NotRequired[JsonValue]
    criteria: NotRequired[NoulCriteria]


class ChoiceQuestion(TypedDict):
    """A question that picks one of the options you define.

    `criteria` maps each option name to a description of when it applies, or to
    `None` to let the name speak for itself.
    """

    type: Literal["choice"]
    instructions: NotRequired[JsonValue]
    criteria: dict[str, JsonValue]


class ScoreQuestion(TypedDict):
    """A question that rates the content on an ordered rubric.

    `criteria` is an ordered list of level descriptions. The index of each level
    is its score, starting at 0.
    """

    type: Literal["score"]
    instructions: NotRequired[JsonValue]
    criteria: list[JsonValue]


Question = NoulQuestion | ChoiceQuestion | ScoreQuestion
"""A question `PerplexityDecisions` can send."""


class DecisionsInput(TypedDict):
    """Input for one `PerplexityDecisions` call."""

    state: str | dict[str, Any] | list[Any]
    """The content every question refers to: a string, an object, or an array."""

    questions: Mapping[str, Question]
    """Questions keyed by a non-empty name. The answers use the same names."""


class NoulAnswer(BaseModel):
    """Answer to a `noul` question."""

    model_config = ConfigDict(extra="allow")

    type: Literal["noul"]

    noul: float
    """Probability of yes, from 0 to 1. Values near 0.5 mean the model is unsure."""


class ChoiceAnswer(BaseModel):
    """Answer to a `choice` question."""

    model_config = ConfigDict(extra="allow")

    type: Literal["choice"]

    choice: str
    """The option with the highest probability."""

    confidence: float
    """Confidence from 0 to 1, computed from `probabilities`."""

    probabilities: dict[str, float]
    """Probability of each option, keyed by option name."""


class ScoreAnswer(BaseModel):
    """Answer to a `score` question."""

    model_config = ConfigDict(extra="allow")

    type: Literal["score"]

    score: float
    """Probability-weighted average of the level indices. Can fall between levels."""

    confidence: float
    """Confidence from 0 to 1, computed from `probabilities`."""

    legend: dict[str, JsonValue]
    """Level index, as a string, mapped back to its `criteria` entry."""

    probabilities: dict[str, float]
    """Probability of each level, keyed like `legend`."""


Answer = Annotated[NoulAnswer | ChoiceAnswer | ScoreAnswer, Field(discriminator="type")]
"""One answer. Its `type` matches the question's `type`."""


class DecisionsUsage(BaseModel):
    """Token counts for one request."""

    model_config = ConfigDict(extra="allow")

    input_tokens: int
    output_tokens: int


class DecisionsResponse(BaseModel):
    """Answers keyed by question name, plus the model name and token usage."""

    model_config = ConfigDict(extra="allow")

    model: str
    """The model name you sent, echoed back."""

    answers: dict[str, Answer]
    """One answer per question, under the question's name."""

    usage: DecisionsUsage
    """Token counts for the request."""


def _build_body(model: str, input: DecisionsInput) -> dict[str, Any]:
    questions = input["questions"]
    for name, question in questions.items():
        question_type = question.get("type") if isinstance(question, Mapping) else None
        if question_type not in _SUPPORTED_QUESTION_TYPES:
            msg = (
                "`PerplexityDecisions` supports `noul`, `choice` and `score` "
                f"questions. Question {name!r} has type {question_type!r}."
            )
            raise ValueError(msg)
    return {"model": model, "state": input["state"], "questions": dict(questions)}


@beta()
class PerplexityDecisions(RunnableSerializable[DecisionsInput, DecisionsResponse]):
    """Ask typed questions about content with the Perplexity Decisions API.

    A decision model reads `state` and returns one answer per named question,
    with probabilities instead of generated text. Your code compares the numbers
    against its own thresholds.

    Setup:
        Set the `PPLX_API_KEY` (or `PERPLEXITY_API_KEY`) environment variable, or
        pass the key as `api_key`.

        ```bash
        pip install -U langchain-perplexity
        export PPLX_API_KEY=your_api_key
        ```

        Docs: https://docs.perplexity.ai/docs/decisions/decisions.md

    Invoke:
        ```python
        from langchain_perplexity import PerplexityDecisions

        decisions = PerplexityDecisions()
        response = decisions.invoke(
            {
                "state": "The headphones sound great, but the battery died.",
                "questions": {
                    "defect": {
                        "type": "noul",
                        "instructions": "Does the review report a product defect?",
                    },
                    "sentiment": {
                        "type": "choice",
                        "instructions": "What is the overall sentiment?",
                        "criteria": {"positive": None, "mixed": None, "negative": None},
                    },
                    "severity": {
                        "type": "score",
                        "instructions": "How severe is the reported problem?",
                        "criteria": ["Cosmetic", "Inconvenient", "Product unusable"],
                    },
                },
            }
        )
        response.answers["defect"].noul
        ```

    This class sends `noul`, `choice` and `score` questions to
    `POST https://api.perplexity.ai/v1/decisions`. It does not cover `locate`
    questions, web grounding (`mode`), or the Batch API, and `state` must be a
    JSON string, object, or array. Request limits are checked by the API, and
    its errors are raised as the Perplexity Python library's exceptions.
    """

    model: str = DEFAULT_MODEL
    """Decision model name.

    `pplx-decider-latest` follows the newest model and can move to a newer one.
    Name a versioned model, such as `pplx-decider-v1.3`, to keep thresholds stable.
    """

    pplx_api_key: SecretStr | None = Field(
        default_factory=secret_from_env(
            ["PPLX_API_KEY", "PERPLEXITY_API_KEY"], default=None
        ),
        alias="api_key",
        repr=False,
    )
    """Perplexity API key. Reads from `PPLX_API_KEY` or `PERPLEXITY_API_KEY`."""

    request_timeout: float | None = Field(default=None, alias="timeout")
    """Timeout in seconds for requests to the Decisions API."""

    max_retries: int = 2
    """Maximum number of retries the Perplexity Python library makes."""

    client: Any = Field(default=None, exclude=True, repr=False)
    """Perplexity client (set automatically)."""

    async_client: Any = Field(default=None, exclude=True, repr=False)
    """Async Perplexity client (set automatically)."""

    model_config = ConfigDict(populate_by_name=True, arbitrary_types_allowed=True)

    @property
    def lc_secrets(self) -> dict[str, str]:
        """Map secret field names to their environment variable names."""
        return {"pplx_api_key": "PPLX_API_KEY"}

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        """Build the Perplexity clients."""
        if self.client is not None and self.async_client is not None:
            return self
        if not self.pplx_api_key:
            msg = (
                "Perplexity API key not provided. Pass `api_key` to "
                "PerplexityDecisions, or set the `PPLX_API_KEY` or "
                "`PERPLEXITY_API_KEY` environment variable."
            )
            raise ValueError(msg)
        client_params: dict[str, Any] = {
            "api_key": self.pplx_api_key.get_secret_value(),
            "max_retries": self.max_retries,
        }
        if self.request_timeout is not None:
            client_params["timeout"] = self.request_timeout
        if self.client is None:
            self.client = Perplexity(**client_params)
        if self.async_client is None:
            self.async_client = AsyncPerplexity(**client_params)
        return self

    def _decide(self, input: DecisionsInput) -> DecisionsResponse:
        body = _build_body(self.model, input)
        data = self.client.post(_DECISIONS_PATH, body=body, cast_to=object)
        return DecisionsResponse.model_validate(data)

    async def _adecide(self, input: DecisionsInput) -> DecisionsResponse:
        body = _build_body(self.model, input)
        data = await self.async_client.post(_DECISIONS_PATH, body=body, cast_to=object)
        return DecisionsResponse.model_validate(data)

    def invoke(
        self,
        input: DecisionsInput,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> DecisionsResponse:
        """Send one Decisions request.

        Args:
            input: `state` and `questions`.
            config: Runnable configuration for callbacks, tags, and metadata.
            **kwargs: Ignored.

        Returns:
            One answer per question, the model name, and token usage.

        Raises:
            ValueError: If a question type is not `noul`, `choice` or `score`.
        """
        return self._call_with_config(self._decide, input, config)

    async def ainvoke(
        self,
        input: DecisionsInput,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> DecisionsResponse:
        """Send one Decisions request asynchronously.

        Args:
            input: `state` and `questions`.
            config: Runnable configuration for callbacks, tags, and metadata.
            **kwargs: Ignored.

        Returns:
            One answer per question, the model name, and token usage.

        Raises:
            ValueError: If a question type is not `noul`, `choice` or `score`.
        """
        return await self._acall_with_config(self._adecide, input, config)


__all__ = [
    "DEFAULT_MODEL",
    "Answer",
    "ChoiceAnswer",
    "ChoiceQuestion",
    "DecisionsInput",
    "DecisionsResponse",
    "DecisionsUsage",
    "NoulAnswer",
    "NoulCriteria",
    "NoulQuestion",
    "PerplexityDecisions",
    "Question",
    "ScoreAnswer",
    "ScoreQuestion",
]
