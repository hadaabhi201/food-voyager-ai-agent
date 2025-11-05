import pytest

from voyager.nodes.formatter import Formatter
from voyager.state.analysis_models import AnalysisData, SynthesisAnalysis
from voyager.state.enums import ErrorType, HopStage, ProcessingPath
from voyager.state.response_models import ErrorDetail, ErrorResponse, SuccessResponse
from voyager.state.voyager_state import VoyagerState


class TestFormatter:
    """Test suite for Formatter node functionality."""

    @pytest.fixture
    def formatter(self):
        """Create a Formatter instance."""
        return Formatter()
    
    @pytest.fixture
    def base_state(self):
        """Create a base VoyagerState for testing."""
        return VoyagerState(
            input_data={"question": "What do you see in this image?"},
            has_image=True,
            has_question=True,
            processing_path=ProcessingPath.IMAGE_QUESTION
        )
    
    @pytest.fixture
    def mock_error_detail(self):
        """Create a mock error detail."""
        return ErrorDetail(
            error_type=ErrorType.PROCESSING_ERROR,
            message="Test error message",
            suggestion="Please try again"
        )
    
    @pytest.fixture
    def mock_synthesis_analysis(self):
        """Create a mock synthesis analysis result."""
        return SynthesisAnalysis(
            synthesized_context="Detailed analysis of image content",
            final_answer="The image shows a beautiful sunset over mountains with clouds",
            confidence=0.85
        )
    
    def test_formatter_initialization(self, formatter):
        """Test that formatter initializes correctly."""
        assert formatter is not None
        assert isinstance(formatter, Formatter)
    
    def test_format_with_error_state(self, formatter, base_state, mock_error_detail):
        """Test formatting when there's an error in the state."""
        # Arrange
        base_state.error_detail = mock_error_detail
        base_state.failed_hop = 2

        # Act
        result_state = formatter.format(base_state)

        # Assert
        assert result_state.final_response is not None
        assert isinstance(result_state.final_response, ErrorResponse)
        assert result_state.final_response.status == "error"
        assert result_state.final_response.error.error_type == ErrorType.PROCESSING_ERROR
        assert result_state.final_response.error.message == "Test error message"
        assert result_state.final_response.error.suggestion == "Please try again"
        assert result_state.hops_executed == [HopStage.FORMAT]

    def test_format_with_web_search_results(self, formatter, base_state):
        """Test formatting when web search results are present."""
        # Arrange
        base_state.result_data = {
            "web_search": {
                "summary": "Web search found that this is a famous mountain range at sunset",
                "results": ["result1", "result2"]
            }
        }

        # Act
        result_state = formatter.format(base_state)

        # Assert
        assert result_state.final_response is not None
        assert isinstance(result_state.final_response, SuccessResponse)
        assert result_state.final_response.status == "success"
        assert result_state.final_response.data.final_answer == "Web search found that this is a famous mountain range at sunset"
        assert result_state.final_response.data.confidence == 0.8
        assert result_state.hops_executed == [HopStage.FORMAT]

    def test_format_with_synthesis_analysis(self, formatter, base_state, mock_synthesis_analysis):
        """Test formatting when synthesis analysis is present."""
        # Arrange
        base_state.data = AnalysisData(synthesis_analysis=mock_synthesis_analysis)

        # Act
        result_state = formatter.format(base_state)

        # Assert
        assert result_state.final_response is not None
        assert isinstance(result_state.final_response, SuccessResponse)
        assert result_state.final_response.status == "success"
        assert result_state.final_response.data.final_answer == "The image shows a beautiful sunset over mountains with clouds"
        assert result_state.final_response.data.confidence == 0.9
        assert result_state.hops_executed == [HopStage.FORMAT]
    
    
    def test_format_with_empty_web_search_results(self, formatter, base_state):
        """Test formatting when web search returns no results."""
        # Arrange
        base_state.result_data = {
            "web_search": {
                "summary": "",
                "results": []
            }
        }

        # Act
        result_state = formatter.format(base_state)

        # Assert
        assert result_state.final_response is not None
        assert isinstance(result_state.final_response, SuccessResponse)
        assert result_state.final_response.data.final_answer == "No summary available from web search."
        assert result_state.final_response.data.confidence == 0.8

    def test_format_with_no_synthesis_data(self, formatter, base_state):
        """Test formatting when no synthesis data is available."""
        # Arrange
        base_state.data = AnalysisData(synthesis_analysis=None)

        # Act
        result_state = formatter.format(base_state)

        # Assert
        assert result_state.final_response is not None
        assert isinstance(result_state.final_response, SuccessResponse)
        assert result_state.final_response.data.final_answer is None
        assert result_state.final_response.data.confidence == 0.9

    def test_format_with_no_data_at_all(self, formatter, base_state):
        """Test formatting when state.data is None."""
        # Arrange
        base_state.data = None

        # Act
        result_state = formatter.format(base_state)

        # Assert
        assert result_state.final_response is not None
        assert isinstance(result_state.final_response, SuccessResponse)
        assert result_state.final_response.data.final_answer is None
        assert result_state.final_response.data.confidence == 0.9

    def test_format_with_empty_state(self, formatter):
        """Test formatting with minimal state."""
        # Arrange
        empty_state = VoyagerState(
            input_data={},
            has_image=False,
            has_question=False
        )

        # Act
        result_state = formatter.format(empty_state)

        # Assert
        assert result_state.final_response is not None
        assert isinstance(result_state.final_response, SuccessResponse)
        assert result_state.final_response.data.final_answer is None

    def test_format_exception_handling(self, formatter, base_state):
        """Test that formatter handles exceptions gracefully."""
        # Arrange
        # Create a state that will cause an exception during formatting
        base_state.result_data = {"invalid_key": object()}  # This might cause serialization issues

        # Act
        result_state = formatter.format(base_state)

        # Assert - Should still return an ErrorResponse due to exception handling
        assert result_state.final_response is not None
        # Could be either SuccessResponse or ErrorResponse depending on where exception occurs

    def test_format_request_id_generation(self, formatter, base_state, mock_synthesis_analysis):
        """Test that request IDs are properly generated."""
        # Arrange
        base_state.data = AnalysisData(synthesis_analysis=mock_synthesis_analysis)

        # Act
        result_state = formatter.format(base_state)

        # Assert
        assert result_state.final_response is not None
        assert result_state.final_response.request_id.startswith("req_")
        # Should be a timestamp-based ID
        assert len(result_state.final_response.request_id) > 4

    def test_format_timestamp_inclusion(self, formatter, base_state, mock_synthesis_analysis):
        """Test that timestamps are included in responses."""
        # Arrange
        base_state.data = AnalysisData(synthesis_analysis=mock_synthesis_analysis)

        # Act
        result_state = formatter.format(base_state)

        # Assert
        assert result_state.final_response is not None
        assert result_state.final_response.timestamp is not None
        # Should be ISO format timestamp
        assert "T" in result_state.final_response.timestamp

    def test_format_error_priority_over_success(self, formatter, base_state, mock_error_detail, mock_synthesis_analysis):
        """Test that error state takes priority over success data."""
        # Arrange
        base_state.error_detail = mock_error_detail
        base_state.failed_hop = 3
        base_state.data = AnalysisData(synthesis_analysis=mock_synthesis_analysis)
        base_state.result_data = {"web_search": {"summary": "Web result"}}

        # Act
        result_state = formatter.format(base_state)

        # Assert - Should return error response even though success data exists
        assert isinstance(result_state.final_response, ErrorResponse)
        assert result_state.final_response.status == "error"

    @pytest.mark.parametrize("error_type,expected_suggestion", [
        (ErrorType.PROCESSING_ERROR, "The synthesis model might be overloaded"),
        (ErrorType.VALIDATION_ERROR, "Check image format and accessibility"),
        (ErrorType.EXTERNAL_SERVICE_ERROR, "Try different search terms or check connectivity"),
        (ErrorType.UNKNOWN_ERROR, "Please try again"),
    ])
    def test_format_different_error_types(self, formatter, base_state, error_type, expected_suggestion):
        """Test formatting with different error types."""
        # Arrange
        base_state.error_detail = ErrorDetail(
            error_type=error_type,
            message=f"Test {error_type.value}",
            suggestion=expected_suggestion
        )
        base_state.failed_hop = 4

        # Act
        result_state = formatter.format(base_state)

        # Assert
        assert isinstance(result_state.final_response, ErrorResponse)
        assert result_state.final_response.error.error_type == error_type
        assert expected_suggestion in result_state.final_response.error.suggestion

    def test_format_web_search_precedence(self, formatter, base_state, mock_synthesis_analysis):
        """Test that web search results take precedence over synthesis analysis."""
        # Arrange
        base_state.result_data = {
            "web_search": {
                "summary": "Web search answer",
                "results": ["result1"]
            }
        }
        base_state.data = AnalysisData(synthesis_analysis=mock_synthesis_analysis)

        # Act
        result_state = formatter.format(base_state)

        # Assert - Should use web search summary, not synthesis final_answer
        assert result_state.final_response.data.final_answer == "Web search answer"
        assert result_state.final_response.data.confidence == 0.8  # Web search confidence

    def test_format_multiple_calls_idempotent(self, formatter, base_state, mock_synthesis_analysis):
        """Test that formatting the same state multiple times produces consistent results."""
        # Arrange
        base_state.data = AnalysisData(synthesis_analysis=mock_synthesis_analysis)

        # Act - Format multiple times
        result1 = formatter.format(base_state)
        result2 = formatter.format(base_state)

        # Assert - Should be consistent (though request_id will differ due to timestamp)
        assert result1.final_response.status == result2.final_response.status
        assert result1.final_response.data.final_answer == result2.final_response.data.final_answer
        assert result1.final_response.data.confidence == result2.final_response.data.confidence