import time
from typing import Optional
from langgraph.graph import StateGraph, END

from voyager.nodes.retriever_node import Retriever
from voyager.nodes.synthesizer_node import Synthesizer
from voyager.nodes.web_search import WebSearch
from voyager.state.enums import ErrorType, HopStage, ProcessingPath
from voyager.state.response_models import ErrorDetail, ErrorResponse
from utils.logger import get_logger
from voyager.state.voyager_state import VoyagerState
from voyager.nodes.image_analyzer import ImageAnalyzer
from voyager.nodes.planner_node import PlannerNode
from voyager.nodes.formatter import Formatter
from voyager.state.analysis_models import AnalysisData

from voyager.context.session_context import session_context


logger = get_logger(__name__)

class BasicAgent:
    """Dynamic, hop-aware LangGraph for Voyager-MM multimodal reasoning."""

    def __init__(self) -> None:
        logger.info("Initializing Voyager-MM LangGraph Agent..")
        self.graph = self._build_graph()
        self.compiled_graph = self.graph.compile()
        logger.info("Voyager-MM initialized!")
    
    def _build_graph(self):
        graph = StateGraph(VoyagerState)

        # Initialize nodes
        image_analyzer_node = ImageAnalyzer()
        planner_node = PlannerNode()
        retriever_node = Retriever()
        synthesizer_node = Synthesizer()
        web_search_node =  WebSearch()
        formatter_node = Formatter()

        # --- Register Nodes ---
        graph.add_node("router", routing_node)
        graph.add_node("image_analyzer", image_analyzer_node.analyze_image)
        graph.add_node("planner", planner_node.planner)
        graph.add_node("retriever", retriever_node.retrieve)
        graph.add_node("synthesizer", synthesizer_node.synthesize)
        graph.add_node("web_search", web_search_node.search)
        graph.add_node("formatter", formatter_node.format)

        # --- Entry and conditional flow ---
        graph.set_entry_point("router")

        # Add conditional edges based on processing path
        graph.add_conditional_edges(
            "router",
            route_based_on_processing_path,
            {
                "image_analyzer": "image_analyzer",
                "planner": "planner",
                "retriever": "retriever", 
                "web_search": "web_search",
                "formatter": "formatter"
            }
        )        

        # Add conditional edges from image_analyzer
        graph.add_conditional_edges(
            "image_analyzer",
            route_after_image_analysis,
            {
                "planner": "planner",
                "synthesizer": "synthesizer",
                "formatter": "formatter"
            }
        )

        
        # Add conditional edges from web_search
        graph.add_conditional_edges(
            "web_search",
            route_after_web_search,
            {
                "formatter": "formatter"
            }
        )

        # Add edges for other nodes
        graph.add_conditional_edges(
            "planner",
            route_after_planner,
            {
                "retriever": "retriever",
                "synthesizer": "synthesizer"
            }
        )
        
        graph.add_edge("retriever", "synthesizer")
        graph.add_edge("synthesizer", "formatter")
        graph.add_edge("formatter", END)
       
        return graph
    
    def __call__(
            self, 
            image_path: Optional[str] = None, 
            question: Optional[str] = None,
            session_id: str = "default",
        )  -> str:
        """Execute the Voyager-MM pipeline for a single question."""
        try:
            # Process only one question at a time
            if question and "\n" in question:
                # Extract first question if multiple are provided
                question = question.split("\n")[0].strip()
                logger.info(f"Multiple questions detected, processing only: {question}")
            
            # Load existing session if available
            cached_image_analysis = None

            if session_id:
                session_data = session_context.get(session_id)
                if session_data:
                    cached_image_analysis = (
                        session_data.get("state", {}).get("image_analysis")
                        or session_data.get("image_analysis")
                    )
                    logger.info(f"Loaded cached image analysis for session: {session_id}")
                else:
                    logger.info(f"No existing session found for ID: {session_id}")


            # Initialize state
            initial_state = VoyagerState(
                input_data={"image": image_path, "question": question},
                has_image=bool(image_path),
                has_question=bool(question),
                processing_start_time=time.time(),
                session_id=session_id,
            )

        # Attach cached image analysis if available
            if cached_image_analysis:
                if not initial_state.data:
                    initial_state.data = AnalysisData()
                initial_state.data.image_analysis = cached_image_analysis
                logger.info("Attached cached image analysis to initial state.")

            logger.info(f"Starting graph execution with:")
            logger.info(f"  - Image: {image_path}")
            logger.info(f"  - Question: {question}")
            logger.info(f"  - Has image: {initial_state.has_image}")
            logger.info(f"  - Has question: {initial_state.has_question}")

            # Execute the graph with the initial state
            logger.info("Invoking compiled graph...")
            result = self.compiled_graph.invoke(initial_state)
            
            # Get the final state from the graph execution
            final_state = VoyagerState(**result) if isinstance(result, dict) else result

            # Compute duration and mark success and save the session
            final_state.finalize_success()

            logger.info(f"Session_id is: {session_id}")
            
            # Persist session AFTER successful run
            if final_state.data and final_state.data.image_analysis:
                session_context.upsert(
                    session_id,
                    final_state.data.image_analysis
                )
                logger.info(f"Saved image analysis to session: {session_id}")

            logger.info("Graph execution completed successfully.")
            logger.info(f"Processing time: {final_state.processing_time_ms}ms")
            logger.info(f"Final processing path: {final_state.processing_path}")
            logger.info(f"Hops executed: {final_state.hops_executed}")

            # Ensure final_response is present before calling serialization
            if final_state.final_response is None:
                logger.error("Final response is None after graph execution; returning an error response.")
                final_state.final_response = ErrorResponse(
                    request_id=f"req_{int(time.time() * 1000)}",
                    error=ErrorDetail(
                        error_type=ErrorType.UNKNOWN_ERROR,
                        message="No final response was produced by the graph execution.",
                        suggestion="Please retry the request."
                    )
                )

            return final_state.final_response.model_dump_json(indent=2)
        
        except Exception as e:
            logger.error(f"Graph execution failed: {e}", exc_info=True)
            error_response = ErrorResponse(
                request_id=f"req_{int(time.time() * 1000)}",
                error=ErrorDetail(
                    error_type=ErrorType.UNKNOWN_ERROR,
                    message=str(e),
                    suggestion="Unexpected graph failure. Please retry."
                )
            )
            return error_response.model_dump_json(indent=2)


# ==========================================================
# Routing & Decision Logic
# ==========================================================
def routing_node(state: VoyagerState) -> VoyagerState:
    """Set processing path and starting hop based on image/question availability."""
    image = state.input_data.get("image") if state.input_data else None
    question = state.input_data.get("question") if state.input_data else None
    
    # check for previous image analysis from session
    previous_analysis = None
    if state.session_id:
        session_data = session_context.get(state.session_id)
        if session_data:
            previous_analysis = (
                session_data.get("state", {}).get("image_analysis")
                or session_data.get("image_analysis")
            )

    if previous_analysis and question and not image:
        logger.info("Follow-up question detected. Reusing cached image analysis.")
        state.processing_path = ProcessingPath.FOLLOW_UP_QUESTION
        if state.data:
            state.data.image_analysis = previous_analysis
        state.current_hop = HopStage.IMAGE_ANALYSIS

    elif image and question:
        logger.info("New multimodal query detected.")
        state.processing_path = ProcessingPath.IMAGE_QUESTION
        state.current_hop = HopStage.IMAGE_ANALYSIS

    elif image and not question:
        logger.info("Image-only analysis selected.")
        state.processing_path = ProcessingPath.IMAGE_ONLY
        state.current_hop = HopStage.IMAGE_ANALYSIS

    elif image and not question:
        logger.info("Image-only analysis selected.")
        state.processing_path = ProcessingPath.IMAGE_ONLY
        state.current_hop = HopStage.IMAGE_ANALYSIS
    elif question and not image:
        logger.info("Text-only question route selected.")
        state.processing_path = ProcessingPath.QUESTION_ONLY
        state.current_hop = HopStage.WEB_SEARCH
    else:
        logger.error("No valid image or question input detected.")
        state.processing_path = None
    return state


def route_based_on_processing_path(state: VoyagerState) -> str:
    """Route to the appropriate first node based on processing path."""
    path = state.processing_path
    logger.info(f"Routing based on processing path: {state.processing_path}")
    
    if path in {ProcessingPath.IMAGE_ONLY, ProcessingPath.IMAGE_QUESTION, ProcessingPath.FOLLOW_UP_QUESTION}:
        logger.info(f"Routing to image_analyzer for path: {path}")
        return "image_analyzer"
    elif path == ProcessingPath.QUESTION_ONLY:
        logger.info("Routing to web_search for QUESTION_ONLY")
        return "web_search"    
    else:
        logger.warning("No valid processing path, routing to formatter")
        return "formatter"  # Error case


def route_after_image_analysis(state: VoyagerState) -> str:
    """Route after image analysis based on processing path."""
    path = state.processing_path
    logger.info(f"Routing after image analysis with path: {state.processing_path}")
    
    if path == ProcessingPath.IMAGE_ONLY:
        logger.info("IMAGE_ONLY: Routing directly to synthesizer")
        return "synthesizer"  # Skip planner and retriever for image-only
    elif path in {ProcessingPath.IMAGE_QUESTION, ProcessingPath.FOLLOW_UP_QUESTION}:
        logger.info("IMAGE_QUESTION: Routing to planner for full pipeline")
        return "planner"  # Continue with full pipeline
    else:
        logger.warning("Unexpected path after image analysis, routing to formatter")
        return "formatter"  # Fallback
    

def route_after_web_search(state: VoyagerState) -> str:
    """Route after web search based on processing path."""
    logger.info(f"Routing after web search with path: {state.processing_path}")
    logger.info("QUESTION_ONLY: Routing directly to formatter")
    return "formatter"  

def route_after_planner(state: VoyagerState) -> str:
    """Route after planner based on reasoning plan needs_retrieval flag."""
    plan = state.data.reasoning_plan if state.data and state.data.reasoning_plan else None

    if plan and plan.needs_retrieval:
        logger.info("Planner indicates retrieval required → routing to retriever node.")
        return "retriever"
    else:
        logger.info("Planner indicates no retrieval needed → routing to synthesizer node.")
        return "synthesizer"

