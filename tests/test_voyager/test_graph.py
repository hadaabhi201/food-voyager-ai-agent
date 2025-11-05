import pytest
from unittest.mock import patch
from voyager.graph import (
    routing_node,
    route_based_on_processing_path,
    route_after_image_analysis,
    route_after_planner,
    route_after_web_search,
)
from voyager.state.enums import HopStage, ProcessingPath
from voyager.state.voyager_state import VoyagerState
from voyager.state.analysis_models import AnalysisData, ImageAnalysisResult, ReasoningPlan


def make_state(image=None, question=None, result_data=None, data=None):
    """Utility factory to create VoyagerState objects for testing."""
    return VoyagerState(
        input_data={"image": image, "question": question},
        has_image=bool(image),
        has_question=bool(question),
        result_data=result_data or {},
        data=data,
    )


# ==========================================================
# ROUTING NODE TESTS
# ==========================================================
def test_routing_node_image_and_question_new():
    """Should detect new multimodal IMAGE+QUESTION path."""
    state = make_state(image="food.jpg", question="What dish is this?")
    new_state = routing_node(state)
    assert new_state.processing_path == ProcessingPath.IMAGE_QUESTION
    assert new_state.current_hop == HopStage.IMAGE_ANALYSIS


@patch("voyager.graph.session_context")
def test_routing_node_follow_up_question(mock_session_context):
    """Should detect follow-up question and reuse previous image analysis."""
    image_result = ImageAnalysisResult(
        description="A bowl of ramen",
        detected_objects=["noodles", "broth"],
        food_type="Japanese ramen",
        confidence=0.9,
    )

    mock_session_context.get.return_value = {"state": {"image_analysis": image_result}}

    state = VoyagerState(
        input_data={"question": "How many calories does this dish have?"},
        has_image=False,
        has_question=True,
        session_id="user123",
        data=AnalysisData(),
    )

    result = routing_node(state)

    # Verify the session mock was actually called
    mock_session_context.get.assert_called_once_with("user123")
    assert result.processing_path == ProcessingPath.FOLLOW_UP_QUESTION
    assert result.current_hop == HopStage.IMAGE_ANALYSIS
    # assert result.data.image_analysis.food_type == "Japanese ramen"


def test_routing_node_image_only():
    """Should detect IMAGE_ONLY path when only image present."""
    state = make_state(image="pizza.png", question=None)
    new_state = routing_node(state)
    assert new_state.processing_path == ProcessingPath.IMAGE_ONLY


def test_routing_node_question_only():
    """Should detect QUESTION_ONLY path when only question present."""
    state = make_state(image=None, question="What is ramen?")
    new_state = routing_node(state)
    assert new_state.processing_path == ProcessingPath.QUESTION_ONLY


def test_routing_node_invalid_input():
    """Should handle invalid inputs gracefully."""
    state = make_state(image=None, question=None)
    new_state = routing_node(state)
    assert new_state.processing_path is None


# ==========================================================
# ROUTE BASED ON PROCESSING PATH
# ==========================================================
@pytest.mark.parametrize(
    "path,expected",
    [
        (ProcessingPath.IMAGE_ONLY, "image_analyzer"),
        (ProcessingPath.IMAGE_QUESTION, "image_analyzer"),
        (ProcessingPath.QUESTION_ONLY, "web_search"),
        (ProcessingPath.FOLLOW_UP_QUESTION, "image_analyzer"),
        (None, "formatter"),
    ],
)
def test_route_based_on_processing_path(path, expected):
    state = make_state()
    state.processing_path = path
    result = route_based_on_processing_path(state)
    assert result == expected


# ==========================================================
# ROUTE AFTER IMAGE ANALYSIS
# ==========================================================
@pytest.mark.parametrize(
    "path,expected",
    [
        (ProcessingPath.IMAGE_ONLY, "synthesizer"),
        (ProcessingPath.IMAGE_QUESTION, "planner"),
        (ProcessingPath.FOLLOW_UP_QUESTION, "planner"),
        (None, "formatter"),
    ],
)
def test_route_after_image_analysis(path, expected):
    state = make_state()
    state.processing_path = path
    result = route_after_image_analysis(state)
    assert result == expected


# ==========================================================
# ROUTE AFTER PLANNER
# ==========================================================
def test_route_after_planner_with_retrieval():
    """Planner should route to retriever if retrieval is needed."""
    plan = ReasoningPlan(
        question_type="nutrition",
        plan_summary="Analyze nutrient info",
        needs_retrieval=True,
    )
    data = AnalysisData(reasoning_plan=plan)
    state = make_state(data=data)
    result = route_after_planner(state)
    assert result == "retriever"


def test_route_after_planner_no_retrieval():
    """Planner should route directly to synthesizer if retrieval not needed."""
    plan = ReasoningPlan(
        question_type="simple",
        plan_summary="No retrieval required",
        needs_retrieval=False,
    )
    data = AnalysisData(reasoning_plan=plan)
    state = make_state(data=data)
    result = route_after_planner(state)
    assert result == "synthesizer"


def test_route_after_planner_missing_plan():
    """Should default to synthesizer if plan missing or data empty."""
    state = make_state()
    result = route_after_planner(state)
    assert result == "synthesizer"


# ==========================================================
# ROUTE AFTER WEB SEARCH
# ==========================================================
def test_route_after_web_search():
    """Web search always routes directly to formatter."""
    state = make_state()
    state.processing_path = ProcessingPath.QUESTION_ONLY
    result = route_after_web_search(state)
    assert result == "formatter"
