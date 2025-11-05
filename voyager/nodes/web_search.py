

from serpapi import GoogleSearch
from langchain_core.messages import HumanMessage, AIMessage

from voyager.state.enums import ErrorType, HopStage
from voyager.state.voyager_state import VoyagerState
from utils.llm_registry import llm_registry
from utils.logger import get_logger
from utils.config import settings


logger = get_logger(__name__)

class WebSearch:
    """Node: Performs a web search or mock search for text-only queries."""

    def __init__(self, max_results: int = 10, timeout: int = 30):
        self.llm = llm_registry.get_retrieval_llm()
        self.provider = "SerpAPI"
        self.api_key = settings.SERPAPI_KEY
        self.max_results = max_results
        self.timeout= timeout
        logger.info("WebSearchNode initialized using SerpAPI")

    def search(self, state: VoyagerState) -> VoyagerState:
        """Perform live SerpAPI search and use LLM to summarize."""
        try:
            question = state.input_data.get("question")
            state.record_hop(HopStage.WEB_SEARCH)
                           
            logger.info(f"Querying SerpAPI for: {question!r}")
            params = {
                "q": question, 
                "api_key": self.api_key, 
                "num": self.max_results,
                "timeout": self.timeout
            }
            search = GoogleSearch(params)
            results = search.get_dict()

            organic_results = results.get("organic_results", [])

            if not organic_results:
                logger.warning("No results found from SerpAPI.")
                state.result_data = {"web_search": {"query": question, "results": []}}
                return state
            

            # Extract snippet text
            snippets = [
                f"- {r.get('title', '')}: {r.get('snippet', '')}"
                for r in organic_results
                if r.get("title") or r.get("snippet")
            ]
            joined_snippets = "\n".join(snippets)

             # --------------------------------------------------------
            # Summarize using LLM
            # --------------------------------------------------------
            summary_prompt = f"""
You are a reasoning assistant.
Summarize the key answer to the following question using these web search results.

Question: {question}

Results:
{joined_snippets}

Provide a concise answer in one paragraph.
"""
            logger.info("Summarizing SerpAPI results via LLM...")
            response = self.llm.invoke([HumanMessage(content=summary_prompt)])
            
            logger.info(f"LLM response type: {type(response)}")

            if isinstance(response, AIMessage):
                if isinstance(response.content, str):
                    summary = response.content.strip()
                else:
                    summary = str(response.content).strip()
            else:
                # Handle non-AIMessage responses
                summary = str(getattr(response, 'content', response)).strip()

            # --------------------------------------------------------
            # Update state
            # --------------------------------------------------------
            state.result_data = state.result_data or {}
            state.result_data["web_search"] = {                
                "summary": summary,               
            }

            logger.info(f"WebSearchNode completed successfully with {len(organic_results)} results.")
            logger.info(f"Summary: {summary}")
        
        except Exception as e:
            logger.error(f"WebSearchNode error: {e}")
            state.mark_error(HopStage.WEB_SEARCH, e)

        return state

