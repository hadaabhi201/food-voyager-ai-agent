from voyager.state.voyager_state import VoyagerState
from voyager.state.enums import HopStage
from voyager.state.analysis_models import RetrievalResult, AnalysisData
from voyager.retrieval.vector_search import query_collections
from utils.logger import get_logger
from utils.llm_registry import llm_registry


logger = get_logger(__name__)

class Retriever:  
    """Retrieve relevant context from RAG vector collections using refined query."""

    def __init__(self):
        logger.info("RetrieverNode initialized with GPT-4o-mini for retrieval reasoning.")
        self.retrieval_llm = llm_registry.get_retrieval_llm()        
         

    def retrieve(self, state: VoyagerState) -> VoyagerState:
        """Retrieve relevant passages based on the reasoning plan."""
        logger.info("Starting retrieval process...")
        state.record_hop(HopStage.RETRIEVAL)

        try:
            if not state.data:
                state.data = AnalysisData()
            
            # Extract query text
            question = state.input_data.get("question", "")
            plan = state.data.reasoning_plan if state.data else None
            image_data = getattr(state.data, "image_analysis", None)
            food_type = getattr(image_data, "food_type", None)

            if not plan or not plan.needs_retrieval:
                logger.warning("No retrieval needed according to planner. Skipping.")
                return state
            
             # Generate refined retrieval query using LLM
            refine_prompt = (
                "You are a retrieval assistant. "
                "Given the user's question and reasoning plan, produce a concise search query.\n\n"
                f"Question: {question}\n"
                f"Reasoning plan: {plan.plan_summary}\n"
                "Return only the final search query."
            )
            if food_type:
                refine_prompt += f"Detected food type: {food_type}\n"

            refine_prompt += "Return only the final refined query suitable for retrieval."

            logger.info(f"Refined Prompt: {refine_prompt}")

            response = self.retrieval_llm.invoke(refine_prompt)

            # If content is a list, join all string elements
            if isinstance(response.content, list):
                refined_query = ' '.join([item for item in response.content if isinstance(item, str)]).strip()
            else:
                refined_query = response.content.strip()

            logger.info(f"Refined Query: {refined_query}")
            # Query ChromaDB collections
            top_k = 5
            results = query_collections(refined_query, top_k)

            # Wrap results in structured response
            state.data.retrieval_result = RetrievalResult(
                query=refined_query,
                results=results,
                top_k=top_k
            )

            logger.info(f"Retrieved {len(results)} total passages for synthesis.")

        except Exception as e:
            logger.error(f"Retriever node failed: {e}")
            state.mark_error(HopStage.RETRIEVAL, e)

        return state