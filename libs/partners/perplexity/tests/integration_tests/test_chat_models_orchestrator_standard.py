"""Standard integration tests for `ChatPerplexityOrchestrator`."""

from langchain_core.language_models import BaseChatModel
from langchain_tests.integration_tests import ChatModelIntegrationTests

from langchain_perplexity import ChatPerplexityOrchestrator


class TestPerplexityOrchestratorStandard(ChatModelIntegrationTests):
    @property
    def chat_model_class(self) -> type[BaseChatModel]:
        return ChatPerplexityOrchestrator

    @property
    def chat_model_params(self) -> dict:
        return {"model": "perplexity/glm-5.3"}
