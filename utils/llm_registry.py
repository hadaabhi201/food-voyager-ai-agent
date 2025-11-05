from langchain_openai import ChatOpenAI ,OpenAIEmbeddings
from utils.config import settings


class LLMRegistry:
    """Centralized registry for all LLM clients used in Voyager-MM."""

    def __init__(self):
        # Main reasoning model
        self.reasoning_llm = ChatOpenAI(
            base_url="https://models.github.ai/inference",
            model="gpt-4.1",
            temperature=0.2,
            api_key=settings.GITHUB_TOKEN,
        )

        # Lightweight model for retrieval/summarization
        self.retrieval_llm = ChatOpenAI(
            base_url="https://models.github.ai/inference",
            model="gpt-4o-mini",
            temperature=0.3,
            api_key=settings.GITHUB_TOKEN,
        )

        # Lightweight model for embedding the data to vector database
        self.embedded_llm = OpenAIEmbeddings(model="text-embedding-3-small")

    
    def get_reasoning_llm(self):
        return self.reasoning_llm

    def get_retrieval_llm(self):
        return self.retrieval_llm
    
    def get_embedding_model(self):
        return self.embedded_llm


# Singleton instance for all nodes to share
llm_registry = LLMRegistry()