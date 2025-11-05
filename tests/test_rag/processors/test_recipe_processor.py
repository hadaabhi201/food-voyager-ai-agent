from unittest.mock import patch, mock_open
from rag.processors.recipe_processor import process_recipes


@patch("rag.processors.recipe_processor.logger")
@patch("rag.processors.recipe_processor.make_id")
@patch("rag.processors.recipe_processor.clean_text")
@patch("rag.processors.recipe_processor.safe_get")
@patch("builtins.open", new_callable=mock_open, read_data='[{"Title": "Pasta", "Ingredients": "Tomato, Basil", "Instructions": "Boil pasta", "Image_Name": "pasta.png"}]')
@patch("json.load")
def test_process_recipes_success(mock_json_load, mock_open_file, mock_safe_get, mock_clean_text, mock_make_id, mock_logger):
    """Should correctly process a single recipe record."""
    # Mock json.load to return structured data
    mock_json_load.return_value = [
        {
            "Title": "Pasta",
            "Ingredients": "Tomato, Basil",
            "Instructions": "Boil pasta",
            "Image_Name": "pasta.png"
        }
    ]

    # Mock helper returns
    mock_safe_get.side_effect = lambda row, key: row.get(key)
    mock_make_id.return_value = "recipe_123"
    mock_clean_text.side_effect = lambda text: text.strip()

    result = process_recipes("fake_path.json")

    # --- Verify file open and json read ---
    mock_open_file.assert_called_once_with("fake_path.json", "r", encoding="utf-8")
    mock_json_load.assert_called_once()

    # --- Verify helper usage ---
    assert mock_safe_get.call_count >= 3  # Title, Ingredients, Instructions
    mock_make_id.assert_called_once_with("recipe")
    mock_clean_text.assert_called_once()

    # --- Verify result structure ---
    assert isinstance(result, list)
    assert len(result) == 1
    doc = result[0]
    assert doc["id"] == "recipe_123"
    assert "Pasta" in doc["text"]
    assert "Ingredients:" in doc["text"]
    assert "Instructions:" in doc["text"]

    # --- Verify metadata ---
    meta = doc["metadata"]
    assert meta["source"] == "kaggle_food_recipes"
    assert meta["title"] == "Pasta"
    assert meta["image"] == "pasta.png"

    # --- Verify logging ---
    mock_logger.info.assert_called_once_with("Processed 1 recipe records from fake_path.json")

@patch("rag.processors.recipe_processor.logger")
@patch("builtins.open", new_callable=mock_open)
@patch("json.load")
def test_process_recipes_with_empty_ingredient(mock_json_load, mock_open_file, mock_logger):
    """Should correctly process a single recipe record."""
    # Mock json.load to return structured data
    mock_json_load.return_value = [
        {
            "Title": "Pasta",
            "Ingredients": [],
            "Instructions": "Boil pasta",
            "Image_Name": "pasta.png"
        }
    ]

    result = process_recipes("fake_path.json")

    # --- Verify file open and json read ---
    mock_open_file.assert_called_once_with("fake_path.json", "r", encoding="utf-8")
    mock_json_load.assert_called_once()

    # --- Verify result structure ---
    assert isinstance(result, list)
    assert len(result) == 1
    doc = result[0]
    print("doc:", doc)
    assert "Pasta" in doc["text"]
    assert "Ingredients: []" in doc["text"]
    assert "Instructions:" in doc["text"]

    # --- Verify metadata ---
    meta = doc["metadata"]
    assert meta["source"] == "kaggle_food_recipes"
    assert meta["title"] == "Pasta"
    assert meta["image"] == "pasta.png"

    # --- Verify logging ---
    mock_logger.info.assert_called_once_with("Processed 1 recipe records from fake_path.json")


@patch("rag.processors.recipe_processor.logger")
@patch("rag.processors.recipe_processor.make_id", return_value="recipe_001")
@patch("rag.processors.recipe_processor.clean_text", side_effect=lambda t: t)
@patch("rag.processors.recipe_processor.safe_get", side_effect=lambda row, k: row.get(k))
@patch("builtins.open", new_callable=mock_open, read_data="[]")
@patch("json.load")
def test_process_recipes_empty(mock_json_load, mock_open_file, mock_safe_get, mock_clean_text, mock_make_id, mock_logger):
    """ Should handle empty JSON data gracefully."""
    mock_json_load.return_value = []

    result = process_recipes("empty.json")

    # --- Ensure no crash on empty input ---
    assert result == []

    # --- Verify logging and file ops ---
    mock_logger.info.assert_called_once_with("Processed 0 recipe records from empty.json")
    mock_open_file.assert_called_once_with("empty.json", "r", encoding="utf-8")
    mock_json_load.assert_called_once()

@patch("builtins.open", new_callable=mock_open, read_data="[]")
@patch("rag.processors.recipe_processor.logger")
@patch("json.load")
def test_process_recipes_with_real_kaggle_sample(mock_json_load, mock_logger, mock_open_file):
    """Should correctly convert Kaggle JSON sample into recipe and ingredient docs."""

    # --- Prepare real sample dataset ---
    sample_data = [
      {
        "Unnamed: 0": 0,
        "Title": "Miso-Butter Roast Chicken With Acorn Squash Panzanella",
        "Ingredients": "['1 (3½–4-lb.) whole chicken', '2¾ tsp. kosher salt, divided, plus more', '2 small acorn squash (about 3 lb. total)']",
        "Instructions": "Pat chicken dry with paper towels, season all over with salt and roast.",
        "Image_Name": "miso-butter-roast-chicken-acorn-squash-panzanella",
        "Cleaned_Ingredients": "['1 (3½–4-lb.) whole chicken', '2¾ tsp. kosher salt, divided, plus more', '2 small acorn squash (about 3 lb. total)']"
      },
      {
        "Unnamed: 0": 1,
        "Title": "Crispy Salt and Pepper Potatoes",
        "Ingredients": "['2 large egg whites', '1 pound new potatoes', '2 teaspoons kosher salt', '¾ teaspoon black pepper']",
        "Instructions": "Preheat oven to 400°F, coat potatoes with egg whites, salt, and pepper.",
        "Image_Name": "crispy-salt-and-pepper-potatoes-dan-kluger",
        "Cleaned_Ingredients": "['2 large egg whites', '1 pound new potatoes', '2 teaspoons kosher salt', '¾ teaspoon black pepper']"
      }
    ]

    # --- Mock I/O behavior ---
    mock_json_load.return_value = sample_data

    result = process_recipes("fake_path.json")


    # --- Verify file open and json read ---
    mock_open_file.assert_called_once_with("fake_path.json", "r", encoding="utf-8")
    mock_json_load.assert_called_once()
    # --- Verify file open and json read ---
    mock_open_file.assert_called_once_with("fake_path.json", "r", encoding="utf-8")
    mock_json_load.assert_called_once()

    # --- Verify output structure ---
    assert isinstance(result, list)
    assert len(result) == 2

    # --- Validate first recipe ---
    doc = result[0]
    assert set(doc.keys()) == {"id", "text", "metadata"}
    assert doc["id"].startswith("recipe_")
    assert "Miso-Butter Roast Chicken" in doc["text"]
    assert "Ingredients:" in doc["text"]
    assert "Instructions:" in doc["text"]

    meta = doc["metadata"]
    assert meta["source"] == "kaggle_food_recipes"
    assert meta["title"] == "Miso-Butter Roast Chicken With Acorn Squash Panzanella"
    assert meta["image"] == "miso-butter-roast-chicken-acorn-squash-panzanella"

    # --- Validate second recipe ---
    second = result[1]
    assert "Crispy Salt and Pepper Potatoes" in second["text"]
    assert "Ingredients:" in second["text"]
    assert "Instructions:" in second["text"]

    # --- Logger check ---
    mock_logger.info.assert_called_once_with("Processed 2 recipe records from fake_path.json")
    
    
