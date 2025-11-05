import time

from voyager.state.enums import ErrorType, HopStage
from voyager.state.response_models import ErrorDetail, ErrorResponse, ResponseData, SuccessResponse
from voyager.state.voyager_state import VoyagerState
from utils.logger import get_logger

logger = get_logger(__name__)

class Formatter:
    """Final node — formats the state into a structured response."""

    def format(self, state: VoyagerState) -> VoyagerState:
        logger.info("Formatting final structured output...")
        request_id = f"req_{int(time.time() * 1000)}"
        question = state.input_data.get("question") if state.input_data else None

        try:
            state.record_hop(HopStage.FORMAT)

            # ----------------------------------------------------------
            # Case 1: There was an error somewhere in the pipeline
            # ----------------------------------------------------------
            if state.error_detail:
                error = state.error_detail
                logger.error(f"Formatter Error detected in hop {state.failed_hop}: {error.message}")

                state.final_response = ErrorResponse(
                    request_id=request_id,
                    question=question,
                    error=ErrorDetail(
                        error_type=error.error_type,
                        message=error.message,
                        suggestion=error.suggestion,
                    ),
                )
                
                return state

            # ----------------------------------------------------------
            # Case 2: Success — construct structured response
            # ----------------------------------------------------------

            result_data = state.result_data or {}
            # Build unified "data" block
            if "web_search" in result_data:
                web_search_data = result_data["web_search"]
                final_answer = web_search_data.get("summary", "").strip()
                if not final_answer:
                    final_answer = "No summary available from web search."
                    
                response_data = ResponseData(
                    final_answer=final_answer,
                    confidence=0.8  # Web search results typically have high confidence
                )      
            else: 
                synthesis_analysis = state.data.synthesis_analysis if state.data else None
                final_answer = synthesis_analysis.final_answer if synthesis_analysis else None
                confidence = 0.9

                response_data=ResponseData(
                    final_answer=final_answer,
                    confidence=confidence,
                )
            
            # Create the final SuccessResponse
            state.final_response = SuccessResponse(
                question=question,
                request_id=request_id,
                data=response_data,
            )

            logger.info(f"response_data: {response_data}")
            logger.info("Output Formatter: Successfully formatted final structured output.")          
        except Exception as e:
            logger.error(f"Output Formatter exception: {e}")
            state.final_response = ErrorResponse(
                request_id=request_id,
                question=question,
                error=ErrorDetail(
                    error_type=ErrorType.PROCESSING_ERROR,
                    message=str(e),
                    suggestion="An unexpected error occurred during formatting.",
                ),
            )
            
        return state
