import json
from unittest.mock import patch, mock_open
from rag.processors.cuisine_processor import process_cuisines


@patch("rag.processors.cuisine_processor.logger")
@patch("builtins.open", new_callable=mock_open)
def test_process_cuisines_valid_jsonl(mock_open_file, mock_logger):
    """process_cuisines should parse and transform cuisine JSON lines correctly."""
    
    # Sample JSONL data
    sample_lines = [
        json.dumps({
            "name": "Sushi",
            "cuisines": ["Japanese"],
            "area": ["Asia"],
            "countries": ["Japan"],
            "text_description": "A dish made of vinegared rice with seafood."
        }),
        json.dumps({
            "name": "Tacos",
            "cuisines": ["Mexican", "Street Food"],
            "area": ["North America"],
            "countries": ["Mexico"],
            "text_description": "Tortillas filled with seasoned meat and vegetables."
        }),
    ]
    mock_open_file.return_value.readlines.return_value = [line + "\n" for line in sample_lines]

    # Run
    result = process_cuisines("fake_path.jsonl")

    # Assertions
    mock_open_file.assert_called_once_with("fake_path.jsonl", "r", encoding="utf-8")
    assert isinstance(result, list)
    assert len(result) == 2

    first = result[0]
    assert set(first.keys()) == {"id", "text", "metadata"}
    assert first["id"].startswith("cuisine_")
    assert "Sushi" in first["text"]
    assert "Japanese" in first["text"]
    assert "Asia" in first["text"]
    assert "Japan" in first["text"]
    assert "vinegared rice" in first["text"]

    meta = first["metadata"]
    assert meta["source"] == "world_cuisines"
    assert meta["name"] == "Sushi"
    assert "Asia" in meta["region"]
    assert "Japan" in meta["countries"]

    # Logger
    mock_logger.info.assert_called_once_with("Processed 2 cuisine records from fake_path.jsonl")


@patch("rag.processors.cuisine_processor.logger")
@patch("builtins.open", new_callable=mock_open, read_data="\n\n")  # empty file
def test_process_cuisines_empty_file(mock_open_file, mock_logger):
    """Should handle empty file gracefully and return empty list."""
    result = process_cuisines("empty.jsonl")
    mock_open_file.assert_called_once_with("empty.jsonl", "r", encoding="utf-8")
    assert result == []
    mock_logger.info.assert_called_once_with("Processed 0 cuisine records from empty.jsonl")
