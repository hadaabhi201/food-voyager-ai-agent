import pytest
from unittest.mock import patch, MagicMock
from rag.embeddings.recipe_ingestor import ingest_kaggle_data


@pytest.fixture
def sample_docs():
    """Return mock processed recipe documents."""
    return [
        {
            "id": "recipe_1",
            "text": "Title: Pasta\nIngredients: Tomato, Basil",
            "metadata": {"title": "Pasta"},
        },
        {
            "id": "recipe_2",
            "text": "Title: Salad\nIngredients: Lettuce, Olive Oil",
            "metadata": {"title": "Salad"},
        },
        {
            "id": "recipe_3",
            "text": "Title: Soup\nNo ingredients listed",
            "metadata": {"title": "Soup"},
        },
    ]


@patch("rag.embeddings.recipe_ingestor.ingest_documents")
@patch("rag.embeddings.recipe_ingestor.process_recipes")
@patch("rag.embeddings.recipe_ingestor.get_client")
def test_ingest_kaggle_data_success(mock_get_client, mock_process, mock_ingest, sample_docs):
    """Test that recipes and ingredients are correctly split and ingested."""
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client
    mock_process.return_value = sample_docs
    mock_ingest.side_effect = [3, 2]  # recipes, ingredients totals

    result = ingest_kaggle_data("fake_path.csv")

    # Verify processing called
    mock_process.assert_called_once_with("fake_path.csv")

    # Verify client initialized
    mock_get_client.assert_called_once()

    # Verify both ingest_documents calls made
    assert mock_ingest.call_count == 2

    # First call: recipes
    first_call = mock_ingest.call_args_list[0]
    assert first_call.args[1] == "food_recipes"
    assert len(first_call.args[2]) == 3  # 3 recipe docs

    # Second call: ingredients
    second_call = mock_ingest.call_args_list[1]
    assert second_call.args[1] == "food_ingredients"
    ingredient_docs = second_call.args[2]
    assert len(ingredient_docs) == 2  # 2 docs with "Ingredients:"
    assert all(d["metadata"]["type"] == "ingredient" for d in ingredient_docs)
    assert all("ingredients:" in d["text"].lower() for d in ingredient_docs)

    # Verify result
    assert result is None  # function returns nothing
    mock_ingest.assert_any_call(mock_client, "food_recipes", sample_docs)
    mock_ingest.assert_any_call(mock_client, "food_ingredients", ingredient_docs)


@patch("rag.embeddings.recipe_ingestor.ingest_documents")
@patch("rag.embeddings.recipe_ingestor.process_recipes", return_value=[])
@patch("rag.embeddings.recipe_ingestor.get_client")
def test_ingest_kaggle_data_empty(mock_get_client, mock_process, mock_ingest):
    """Test when no recipes are returned from processor."""
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    ingest_kaggle_data("empty.csv")

    # Should still call ingest_documents twice (empty docs)
    assert mock_ingest.call_count == 0
    for call in mock_ingest.call_args_list:
        _, collection, docs = call.args
        assert docs == []  # both empty


@patch("rag.embeddings.recipe_ingestor.logger")
@patch("rag.embeddings.recipe_ingestor.ingest_documents")
@patch("rag.embeddings.recipe_ingestor.process_recipes")
@patch("rag.embeddings.recipe_ingestor.get_client")
def test_ingest_kaggle_data_partial_ingredients(mock_get_client, mock_process, mock_ingest, mock_logger):
    """Should correctly filter ingredients when only one doc has Ingredients."""
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client
    mock_process.return_value = [
        {"id": "recipe_1", "text": "Title: Smoothie Ingredients: Banana", "metadata": {"title": "Smoothie"}},
        {"id": "recipe_2", "text": "Title: Coffee", "metadata": {"title": "Coffee"}},
    ]
    mock_ingest.side_effect = [2, 1]

    ingest_kaggle_data("some.csv")

    # Two calls made (recipes + ingredients)
    assert mock_ingest.call_count == 2
    # Ingredient set should contain one item
    ingredient_docs = mock_ingest.call_args_list[1].args[2]
    assert len(ingredient_docs) == 1
    assert ingredient_docs[0]["id"].startswith("ing_")

    mock_logger.info.assert_called_with("Ingested 2 recipes and 1 ingredients into Chroma.")



