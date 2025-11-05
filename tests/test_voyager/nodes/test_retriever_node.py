from unittest.mock import MagicMock, patch
from voyager.nodes.retriever_node import Retriever
from voyager.state.voyager_state import VoyagerState
from voyager.state.enums import HopStage
from voyager.state.analysis_models import AnalysisData, ReasoningPlan, ImageAnalysisResult


@patch("voyager.nodes.retriever_node.query_collections")
@patch("voyager.nodes.retriever_node.llm_registry")
def test_retrieve_with_food_type(mock_llm_registry, mock_query_collections):
    """Should refine query with food type and call query_collections."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="refined ramen nutrition query")
    mock_llm_registry.get_retrieval_llm.return_value = mock_llm

    mock_query_collections.return_value = [{"text": "ramen info", "metadata": {"source": "food_recipes"}}]

    retriever = Retriever()

    state = VoyagerState(
        input_data={"question": "What are the calories in ramen?"},
        has_image=True,
        has_question=True,
    )
    state.data = AnalysisData(
        reasoning_plan=ReasoningPlan(
            question_type="nutrition_query",
            plan_summary="Analyze nutritional aspects of the dish",
            needs_retrieval=True,
        ),
        image_analysis=ImageAnalysisResult(
            description="A bowl of ramen",
            detected_objects=["noodles", "broth"],
            scene_context="Japanese meal",
            confidence=0.9,
        ),
    )
    setattr(state.data.image_analysis, "food_type", "Japanese ramen")

    result_state = retriever.retrieve(state)

    # --- Validation ---
    mock_llm.invoke.assert_called_once()
    prompt = mock_llm.invoke.call_args[0][0]
    assert "Japanese ramen" in prompt
    assert "Analyze nutritional aspects" in prompt

    mock_query_collections.assert_called_once_with("refined ramen nutrition query", 5)

    retrieval_data = getattr(result_state.data, "retrieval_result", None)
    assert retrieval_data is not None, "retrieval_result should be set"
    assert retrieval_data.query == "refined ramen nutrition query"
    assert len(retrieval_data.results) == 1


@patch("voyager.nodes.retriever_node.llm_registry")
def test_retrieve_skips_when_no_retrieval_needed(mock_llm_registry):
    """Should skip retrieval if plan.needs_retrieval is False."""
    retriever = Retriever()
    mock_llm_registry.get_retrieval_llm.return_value = MagicMock()

    state = VoyagerState(
        input_data={"question": "Tell me a joke"},
        has_image=False,
        has_question=True,
    )
    state.data = AnalysisData(
        reasoning_plan=ReasoningPlan(
            question_type="chitchat",
            plan_summary="No data retrieval needed.",
            needs_retrieval=False,
        )
    )

    result = retriever.retrieve(state)

    # LLM and Chroma should not be called
    mock_llm_registry.get_retrieval_llm.return_value.invoke.assert_not_called()
    assert result == state

@patch("voyager.nodes.retriever_node.query_collections", side_effect=Exception("Chroma query failed"))
@patch("voyager.nodes.retriever_node.llm_registry")
def test_retrieve_handles_exception(mock_llm_registry, mock_query_collections):
    """Should mark error when exception occurs during retrieval process."""
    # Arrange: mock LLM returns valid output but Chroma fails
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="refined query")
    mock_llm_registry.get_retrieval_llm.return_value = mock_llm

    retriever = Retriever()

    state = VoyagerState(
        input_data={"question": "What is the protein content in ramen?"},
        has_image=True,
        has_question=True,
    )
    state.data = AnalysisData(
        reasoning_plan=ReasoningPlan(
            question_type="nutrition_query",
            plan_summary="Analyze nutritional content.",
            needs_retrieval=True,
        )
    )

    # Act
    result_state = retriever.retrieve(state)

    # Assert
    assert result_state.error_detail is not None, "Error detail should be recorded on failure"
    assert result_state.failed_hop == HopStage.RETRIEVAL
    assert "Chroma query failed" in result_state.error_detail.message
    assert result_state.error_detail.suggestion is not None and "try different search terms" in result_state.error_detail.suggestion.lower()
    mock_query_collections.assert_called_once()
