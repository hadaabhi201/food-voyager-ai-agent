from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field

from voyager.state.analysis_models import AnalysisData
from voyager.state.enums import ErrorType, HopStage, ProcessingPath
from voyager.state.response_models import ErrorDetail, ErrorResponse, SuccessResponse

class VoyagerState(BaseModel):
    """
    Mutable runtime state shared across LangGraph nodes.
    Tracks routing, execution, and supports multi-question reasoning.
    """

    # --- Input context ---
    input_data: Dict[str, Any] = Field(default_factory=dict)
    has_image: bool
    has_question: bool

     # Session management
    session_id: Optional[str] = None

    # --- Routing & Hops ---
    processing_path: Optional[ProcessingPath] = None
    current_hop: Optional[HopStage] = None
    hops_executed: List[HopStage] = Field(default_factory=list)

    # --- Results ---
    processing_start_time: Optional[float] = None
    result_data: Optional[Dict[str, Any]] = Field(default_factory=dict)
    data: Optional[AnalysisData] = None
    confidence: Optional[float] = None

    # --- Timing ---
    processing_start_time: Optional[float] = None
    processing_time_ms: Optional[int] = None

    # Error
    error_detail: Optional[ErrorDetail] = None
    failed_hop: Optional[HopStage] = None

    # Final structured output
    final_response: Optional[Union[SuccessResponse, ErrorResponse]] = None

 # ==========================================================
    # Hop Tracking
    # ==========================================================
    def record_hop(self, hop: HopStage) -> None:
        """Record the current hop stage and update the execution trace."""
            # Ensure the value is a HopStage enum
        if not isinstance(hop, HopStage):
            hop = HopStage(hop)

        # Append only if not already recorded
        if hop not in self.hops_executed:
            self.hops_executed.append(hop)

        # Update the current hop
        self.current_hop = hop

        
    # ==========================================================
    # Error Handling
    # ==========================================================
    def mark_error(self, hop: HopStage, error: Exception):
        """Register error metadata and suggestion."""
        # Convert to HopStage enum if not already
        if not isinstance(hop, HopStage):
            hop = HopStage(hop)
        try:
            message = str(error) if error else "Unknown error"
        except Exception:
            message = "Unserializable error"

        # Always record the error
        self.failed_hop = hop
        self.error_detail = ErrorDetail(
            error_type=ErrorType.PROCESSING_ERROR,
            message=message,
            suggestion=self._get_suggestion(hop),
        )

    def _get_suggestion(self, hop: HopStage) -> str:
        """Provide user guidance based on failed hop."""
        suggestions = {
            HopStage.IMAGE_ANALYSIS: "Check image format and accessibility.",
            HopStage.PLANNING: "Rephrase your question for better planning.",
            HopStage.RETRIEVAL: "Try different search terms or check connectivity.",
            HopStage.SYNTHESIS: "The synthesis model might be overloaded.",
            HopStage.FORMAT: "Output formatting issue — contact support.",
            HopStage.WEB_SEARCH: "Serp API issue: Google search might be down.",
        }
        return suggestions.get(hop, "Please try again")

    # ==========================================================
    # Finalization
    # ==========================================================
    def finalize_success(self):
        """Compute total time and prepare summary."""
        if self.processing_start_time:
            self.processing_time_ms = int(
                (datetime.now(timezone.utc).timestamp() - self.processing_start_time) * 1000
            )
        return self
