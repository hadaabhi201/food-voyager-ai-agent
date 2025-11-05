from unittest.mock import MagicMock, patch
from voyager.state.analysis_models import ImageAnalysisResult
from voyager.reasoning.food_detector import FoodDetector


@patch("voyager.reasoning.food_detector.llm_registry")
def test_detect_food_high_confidence(mock_llm_registry):
    """Should detect food and call LLM to identify food type."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="Italian pasta dish")
    mock_llm_registry.get_retrieval_llm.return_value = mock_llm

    detector = FoodDetector()

    # Image clearly describing food
    img_result = ImageAnalysisResult(
        description="A bowl of delicious spaghetti pasta with tomato sauce",
        detected_objects=["bowl", "pasta", "plate"],
        scene_context="Italian cuisine on a dining table",
        confidence=0.9,
    )

    is_food, conf, food_type = detector.detect_food(img_result)

    assert is_food is True
    assert conf > 0.5
    assert "pasta" in (food_type or "").lower()
    mock_llm.invoke.assert_called_once()


@patch("voyager.reasoning.food_detector.llm_registry")
def test_detect_food_low_confidence(mock_llm_registry):
    """Should skip LLM when confidence is too low."""
    mock_llm_registry.get_retrieval_llm.return_value = MagicMock()

    detector = FoodDetector()

    img_result = ImageAnalysisResult(
        description="A person standing near a car on the street",
        detected_objects=["car", "person"],
        scene_context="urban outdoor scene",
        confidence=0.8,
    )

    is_food, conf, food_type = detector.detect_food(img_result)

    assert is_food is False
    assert conf <= 0.5
    assert food_type is None
    mock_llm_registry.invoke.assert_not_called()
  

@patch("voyager.reasoning.food_detector.llm_registry")
def test_detect_food_handles_empty_objects(mock_llm_registry):
    """Should safely return False when no objects detected."""
    mock_llm_registry.get_retrieval_llm.return_value = MagicMock()

    detector = FoodDetector()
    img_result = ImageAnalysisResult(
        description="Nothing to see here",
        detected_objects=[],
        scene_context=None,
    )

    is_food, conf, food_type = detector.detect_food(img_result)
    assert (is_food, conf, food_type) == (False, 0.0, None)

@patch("voyager.reasoning.food_detector.logger")
@patch("voyager.reasoning.food_detector.llm_registry")
def test_detect_food_llm_exception(mock_llm_registry, mock_logger):
    """Should catch and log exception when LLM invoke fails."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = RuntimeError("Mock LLM failure")
    mock_llm_registry.get_retrieval_llm.return_value = mock_llm

    detector = FoodDetector()

    img_result = ImageAnalysisResult(
        description="A delicious sushi platter",
        detected_objects=["sushi", "plate", "chopsticks"],
        scene_context="Japanese restaurant",
        confidence=0.9,
    )

    # Should not raise despite LLM failure
    is_food, conf, food_type = detector.detect_food(img_result)

    assert is_food is True
    assert conf > 0.5
    assert food_type is None
    mock_logger.error.assert_any_call("Food type reasoning failed: Mock LLM failure")



