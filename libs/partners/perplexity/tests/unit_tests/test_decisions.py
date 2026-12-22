"""Unit tests for `PerplexityDecisions`."""

import json
from typing import Any

import httpx
import pytest
from perplexity import AsyncPerplexity, BadRequestError, Perplexity

from langchain_perplexity import PerplexityDecisions
from langchain_perplexity.decisions import (
    ChoiceAnswer,
    DecisionsInput,
    NoulAnswer,
    ScoreAnswer,
)

STATE = "The headphones sound great, but the battery died after one day."

QUESTIONS: DecisionsInput = {
    "state": STATE,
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

RESPONSE: dict[str, Any] = {
    "model": "pplx-decider-latest",
    "answers": {
        "defect": {"type": "noul", "noul": 0.97},
        "sentiment": {
            "type": "choice",
            "choice": "mixed",
            "confidence": 0.93,
            "probabilities": {"positive": 0.02, "mixed": 0.95, "negative": 0.03},
        },
        "severity": {
            "type": "score",
            "score": 1.6,
            "confidence": 0.41,
            "legend": {
                "0": "Cosmetic",
                "1": "Inconvenient",
                "2": "Product unusable",
            },
            "probabilities": {"0": 0.05, "1": 0.3, "2": 0.65},
        },
    },
    "usage": {"input_tokens": 120, "output_tokens": 3},
}


def _recorder(
    requests: list[httpx.Request],
    status_code: int = 200,
    payload: dict[str, Any] | None = None,
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = RESPONSE if payload is None else payload
        return httpx.Response(status_code, json=body)

    return httpx.MockTransport(handler)


def _decisions(transport: httpx.MockTransport, **kwargs: Any) -> PerplexityDecisions:
    client = Perplexity(
        api_key="test", max_retries=0, http_client=httpx.Client(transport=transport)
    )
    async_client = AsyncPerplexity(
        api_key="test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=transport),
    )
    return PerplexityDecisions(client=client, async_client=async_client, **kwargs)


def test_initialization() -> None:
    decisions = PerplexityDecisions(api_key="test")
    assert decisions.model == "pplx-decider-latest"
    assert decisions.client is not None
    assert decisions.async_client is not None
    assert "test" not in str(decisions)


def test_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PPLX_API_KEY", raising=False)
    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        PerplexityDecisions()


def test_invoke_sends_request_and_parses_answers() -> None:
    requests: list[httpx.Request] = []
    decisions = _decisions(_recorder(requests))

    response = decisions.invoke(QUESTIONS)

    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert request.url == "https://api.perplexity.ai/v1/decisions"
    assert request.headers["authorization"] == "Bearer test"
    assert json.loads(request.content) == {
        "model": "pplx-decider-latest",
        "state": STATE,
        "questions": QUESTIONS["questions"],
    }

    assert response.model == "pplx-decider-latest"
    assert response.usage.input_tokens == 120
    assert response.usage.output_tokens == 3
    defect = response.answers["defect"]
    assert isinstance(defect, NoulAnswer)
    assert defect.noul == 0.97
    sentiment = response.answers["sentiment"]
    assert isinstance(sentiment, ChoiceAnswer)
    assert sentiment.choice == "mixed"
    assert sentiment.probabilities["mixed"] == 0.95
    severity = response.answers["severity"]
    assert isinstance(severity, ScoreAnswer)
    assert severity.score == 1.6
    assert severity.legend["2"] == "Product unusable"


def test_custom_model_and_extra_response_fields() -> None:
    requests: list[httpx.Request] = []
    payload = {**RESPONSE, "model": "pplx-decider-v1.3", "search_results": []}
    transport = _recorder(requests, payload=payload)
    decisions = _decisions(transport, model="pplx-decider-v1.3")

    response = decisions.invoke(QUESTIONS)

    assert json.loads(requests[0].content)["model"] == "pplx-decider-v1.3"
    assert response.model == "pplx-decider-v1.3"
    assert response.model_extra == {"search_results": []}


async def test_ainvoke() -> None:
    requests: list[httpx.Request] = []
    decisions = _decisions(_recorder(requests))

    response = await decisions.ainvoke(QUESTIONS)

    assert len(requests) == 1
    assert requests[0].url == "https://api.perplexity.ai/v1/decisions"
    assert isinstance(response.answers["defect"], NoulAnswer)


def test_unsupported_question_type_is_not_sent() -> None:
    requests: list[httpx.Request] = []
    decisions = _decisions(_recorder(requests))

    locate: Any = {"type": "locate", "instructions": "Battery"}

    with pytest.raises(ValueError, match="'find'.*'locate'"):
        decisions.invoke({"state": STATE, "questions": {"find": locate}})
    assert requests == []


def test_api_error_is_raised() -> None:
    requests: list[httpx.Request] = []
    error = {
        "error": {
            "message": "noul question needs instructions or criteria",
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        }
    }
    decisions = _decisions(_recorder(requests, status_code=400, payload=error))

    with pytest.raises(BadRequestError):
        decisions.invoke({"state": STATE, "questions": {"defect": {"type": "noul"}}})
    assert len(requests) == 1
