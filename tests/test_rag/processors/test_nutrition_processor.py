import json
from unittest.mock import patch, mock_open
from rag.processors.nutrition_processor import process_nutrition


@patch("rag.processors.nutrition_processor.logger")
@patch("builtins.open", new_callable=mock_open)
def test_process_nutrition_valid(mock_open_file, mock_logger):
    """process_nutrition should parse USDA FoundationFoods data into structured records."""

    # Sample USDA-like data
    sample_data = {
        "FoundationFoods": [
            {
                "description": "Apple, raw",
                "foodClass": "Fruit",
                "foodNutrients": [
                    {"nutrient": {"name": "Carbohydrate"}},
                    {"nutrient": {"name": "Fiber"}},
                    {"nutrient": {"name": "Vitamin C"}},
                ],
            },
            {
                "description": "Chicken, grilled",
                "foodClass": "Meat",
                "foodNutrients": [
                    {"nutrient": {"name": "Protein"}},
                    {"nutrient": {"name": "Iron"}},
                ],
            },
        ]
    }

    # Mock open -> return JSON string
    mock_open_file.return_value.read.return_value = json.dumps(sample_data)
    mock_open_file.return_value.__enter__.return_value = mock_open_file.return_value
    mock_open_file.return_value.__iter__.return_value = iter(json.dumps(sample_data))

    # Run
    result = process_nutrition("fake_usda.json")

    # Verify open call
    mock_open_file.assert_called_once_with("fake_usda.json", "r", encoding="utf-8")

    # Verify structure
    assert isinstance(result, list)
    assert len(result) == 2

    first = result[0]
    assert set(first.keys()) == {"id", "text", "metadata"}
    assert first["id"].startswith("1_apple_raw")
    assert "Apple, raw" in first["text"]
    assert "Carbohydrate" in first["text"]
    assert "Fiber" in first["text"]
    assert "Vitamin C" in first["text"]

    meta = first["metadata"]
    assert meta["source"] == "usda_foundation"
    assert meta["food_class"] == "Fruit"
    assert meta["nutrient_count"] == 3

    # Logger check
    mock_logger.info.assert_any_call("Processing 2 USDA nutrition records...")
    mock_logger.info.assert_any_call("Successfully processed 2 USDA nutrition records.")


@patch("rag.processors.nutrition_processor.logger")
@patch("builtins.open", new_callable=mock_open, read_data=json.dumps({"WrongKey": []}))
def test_process_nutrition_invalid_format(mock_open_file, mock_logger):
    """Should return empty list and log error if FoundationFoods key missing."""
    result = process_nutrition("invalid.json")
    assert result == []
    mock_logger.error.assert_called_once_with("Invalid USDA FoundationFoods format.")


@patch("rag.processors.nutrition_processor.logger")
@patch("builtins.open", new_callable=mock_open)
def test_process_nutrition_handles_bad_record(mock_open_file, mock_logger):
    """Should skip bad records but continue processing others."""
    sample_data = {
        "FoundationFoods": [
            {"description": "Valid Food", "foodNutrients": [{"nutrient": {"name": "Protein"}}]},
            {"description": None, "foodNutrients": None},  # will raise error
        ]
    }
    mock_open_file.return_value.read.return_value = json.dumps(sample_data)

    result = process_nutrition("partially_bad.json")

    # One record processed successfully
    assert len(result) == 1
    assert "Valid Food" in result[0]["text"]

    # Verify at least one error log begins with expected text
    error_calls = [call.args[0] for call in mock_logger.error.call_args_list]
    assert any(msg.startswith("Failed to parse record #2") for msg in error_calls)
