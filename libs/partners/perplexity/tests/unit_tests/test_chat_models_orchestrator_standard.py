"""Standard unit tests for `ChatPerplexityOrchestrator`."""

from langchain_core.language_models import BaseChatModel
from langchain_tests.unit_tests import ChatModelUnitTests

from langchain_perplexity import ChatPerplexityOrchestrator

MODEL_NAME = "perplexity/glm-5.3"


class TestPerplexityOrchestratorStandard(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> type[BaseChatModel]:
        return ChatPerplexityOrchestrator

    @property
    def chat_model_params(self) -> dict:
        return {"model": MODEL_NAME}

    @property
    def init_from_env_params(self) -> tuple[dict, dict, dict]:
        return (
            {"PPLX_API_KEY": "api_key"},
            {"model": MODEL_NAME},
            {
                "pplx_api_key": "api_key",
                "pplx_api_base": "https://api.perplexity.ai/orchestrator/v1",
            },
        )
