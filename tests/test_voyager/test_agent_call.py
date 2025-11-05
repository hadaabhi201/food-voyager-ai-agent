import pytest
from unittest.mock import patch, MagicMock
from voyager.graph import BasicAgent
from voyager.state.analysis_models import ImageAnalysisResult, AnalysisData
from voyager.context.session_context import session_context
from voyager.state.voyager_state import VoyagerState


@pytest.fixture
def mock_compiled_graph():
    """Mock compiled graph to return a simple VoyagerState-like object."""
    mock_graph = MagicMock()
    mock_result = MagicMock()
    mock_result.data = AnalysisData(
        image_analysis=ImageAnalysisResult(
            description="A bowl of ramen",
            detected_objects=["noodles", "broth"],
            food_type="Japanese ramen",
            confidence=0.9,
        )
    )
    mock_result.final_response = MagicMock(model_dump_json=lambda indent=2: '{"result": "success"}')
    mock_result.finalize_success = MagicMock()
    mock_result.processing_path = "image_question"
    mock_graph.invoke.return_value = mock_result
    return mock_graph


@patch("voyager.graph.BasicAgent._build_graph")
def test_agent_call_creates_and_reuses_session(mock_build_graph, mock_compiled_graph):
    """Test that the agent creates a session, saves image analysis, and reuses it in a follow-up."""
    # Arrange
    mock_build_graph.return_value.compile.return_value = mock_compiled_graph
    agent = BasicAgent()

    session_id = "test_session_123"
    image_path = "voyager/images/ramen.jpg"
    question1 = "What ingredients are in this?"
    question2 = "How many calories does this dish have?"

    # Act 1: Run first call with image + question (creates session and stores image_analysis)
    result1 = agent(image_path=image_path, question=question1, session_id=session_id)

    # Assert that session is created and image_analysis is stored
    assert session_id in session_context.sessions
    session_data = session_context.get(session_id)
    assert session_data is not None
    assert isinstance(session_data["image_analysis"], ImageAnalysisResult)
    assert session_data["image_analysis"].food_type == "Japanese ramen"


    # Act 2: Run second call (follow-up question, no image)
    with patch.object(agent.compiled_graph, "invoke", return_value=mock_compiled_graph.invoke.return_value) as mock_invoke:
        result2 = agent(question=question2, session_id=session_id)
        mock_invoke.assert_called_once()  # Graph should be invoked again

        cached = session_context.get(session_id)
        assert cached is not None, "Expected session data but got None"
        food_type = getattr(cached["image_analysis"], "food_type", None)
        assert food_type is not None, "Expected food_type to be set in ImageAnalysisResult"

    # Final assertions
    assert result1 == '{"result": "success"}'
    assert result2 == '{"result": "success"}'
