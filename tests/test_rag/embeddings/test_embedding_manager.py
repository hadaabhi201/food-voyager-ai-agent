import pytest
from unittest.mock import patch, MagicMock
from rag.embeddings.embedding_manager import run_embedding_pipeline

@pytest.fixture
def mock_client():
    """Mock Chroma client with get_or_create_collection."""
    client = MagicMock()
    client.get_or_create_collection = MagicMock()
    return client


@patch("rag.embeddings.embedding_manager.ingest_kaggle_data")
@patch("rag.embeddings.embedding_manager.ingest_usda_data")
@patch("rag.embeddings.embedding_manager.ingest_cuisine_data")
@patch("rag.embeddings.embedding_manager.get_client")
def test_run_embedding_pipeline_success(mock_get_client, mock_cuisine, mock_usda, mock_kaggle, mock_client):
    """Test that pipeline runs all ingestion jobs successfully."""
    mock_get_client.return_value = mock_client
    mock_kaggle.return_value = None
    mock_usda.return_value = None
    mock_cuisine.return_value = None

    results = run_embedding_pipeline()

    # Ensure client collections were created
    assert mock_client.get_or_create_collection.call_count == 4

    # Ensure all ingestion jobs ran
    mock_kaggle.assert_called_once()
    mock_usda.assert_called_once()
    mock_cuisine.assert_called_once()

    # Verify results
    assert all(status == "Completed" for status in results.values())
    assert set(results.keys()) == {"Kaggle Recipes", "USDA Nutrition", "World Cuisines"}


@patch("rag.embeddings.embedding_manager.ingest_usda_data", side_effect=Exception("Test failure"))
@patch("rag.embeddings.embedding_manager.ingest_kaggle_data")
@patch("rag.embeddings.embedding_manager.ingest_cuisine_data")
@patch("rag.embeddings.embedding_manager.get_client")
def test_run_embedding_pipeline_partial_failure(mock_get_client, mock_cuisine, mock_kaggle, mock_usda):
    """Test that failure in one ingestion job is handled gracefully."""
    mock_client = MagicMock()
    mock_get_client.return_value = mock_client

    results = run_embedding_pipeline()

    # USDA job should fail
    assert "Failed: Test failure" in results["USDA Nutrition"]
    assert results["Kaggle Recipes"] == "Completed"
    assert results["World Cuisines"] == "Completed"

    # Client collections still verified
    assert mock_client.get_or_create_collection.call_count == 4
