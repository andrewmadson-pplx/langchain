"""Integration tests for the Perplexity Decisions API."""

import os

import pytest

from langchain_perplexity import PerplexityDecisions
from langchain_perplexity.decisions import (
    ChoiceAnswer,
    DecisionsInput,
    NoulAnswer,
    ScoreAnswer,
)

INPUT: DecisionsInput = {
    "state": "The headphones sound great, but the battery died after one day.",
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


@pytest.mark.skipif(
    not (os.environ.get("PPLX_API_KEY") or os.environ.get("PERPLEXITY_API_KEY")),
    reason="PPLX_API_KEY/PERPLEXITY_API_KEY not set",
)
class TestPerplexityDecisions:
    def test_invoke(self) -> None:
        response = PerplexityDecisions().invoke(INPUT)

        assert response.model == "pplx-decider-latest"
        assert set(response.answers) == {"defect", "sentiment", "severity"}
        defect = response.answers["defect"]
        assert isinstance(defect, NoulAnswer)
        assert 0 <= defect.noul <= 1
        sentiment = response.answers["sentiment"]
        assert isinstance(sentiment, ChoiceAnswer)
        assert sentiment.choice in {"positive", "mixed", "negative"}
        severity = response.answers["severity"]
        assert isinstance(severity, ScoreAnswer)
        assert 0 <= severity.score <= 2
        assert response.usage.input_tokens > 0

    async def test_ainvoke(self) -> None:
        response = await PerplexityDecisions().ainvoke(INPUT)

        assert isinstance(response.answers["defect"], NoulAnswer)
