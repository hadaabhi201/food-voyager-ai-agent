import pytest
from unittest.mock import patch, MagicMock
from rag.embeddings.ingestion_utils import ingest_documents


@pytest.fixture
def mock_collection():
    """Mock Chroma collection with an add() method."""
    collection = MagicMock()
    collection.add = MagicMock()
    return collection


@pytest.fixture
def mock_client():
    """Mock client for get_collection."""
    return MagicMock()


@patch("rag.embeddings.ingestion_utils.get_collection")
def test_ingest_documents_success(mock_get_collection, mock_client, mock_collection):
    """Test successful ingestion of documents into ChromaDB."""
    mock_get_collection.return_value = mock_collection

    # Prepare sample data (3 docs, batch_size=2)
    documents = [
        {"id": "1", "text": "Recipe A", "metadata": {"cuisine": "Italian"}},
        {"id": "2", "text": "Recipe B", "metadata": {"cuisine": "French"}},
        {"id": "3", "text": "Recipe C", "metadata": {"cuisine": "Indian"}},
    ]

    total_ingested = ingest_documents(
        client=mock_client,
        collection_name="food_recipes",
        documents=documents,
        batch_size=2,
        max_workers=2,
    )

    # Verify get_collection called
    mock_get_collection.assert_called_once_with(mock_client, "food_recipes")

    # Verify add() was called twice (2 batches)
    assert mock_collection.add.call_count == 2

    # Verify all documents processed
    assert total_ingested == 3


@patch("rag.embeddings.ingestion_utils.get_collection")
def test_ingest_documents_empty_list(mock_get_collection, mock_client):
    """Should return 0 and log warning when no documents are provided."""
    mock_get_collection.return_value = MagicMock()

    total_ingested = ingest_documents(
        client=mock_client,
        collection_name="empty_test",
        documents=[],
        batch_size=2,
    )

    # Should not call get_collection or add()
    mock_get_collection.assert_not_called()
    assert total_ingested == 0


@patch("rag.embeddings.ingestion_utils.get_collection")
def test_ingest_documents_batch_failure(mock_get_collection, mock_client, mock_collection):
    """Should handle errors in one batch gracefully."""
    mock_get_collection.return_value = mock_collection

    # Make add() fail on first call, succeed next
    def fail_first_call(**kwargs):
        if not hasattr(fail_first_call, "called"):
            fail_first_call.called = True
            raise RuntimeError("Simulated failure")
        return None

    mock_collection.add.side_effect = fail_first_call

    documents = [
        {"id": "1", "text": "Doc 1", "metadata": {}},
        {"id": "2", "text": "Doc 2", "metadata": {}},
        {"id": "3", "text": "Doc 3", "metadata": {}},
    ]

    total_completed = ingest_documents(
        client=mock_client,
        collection_name="faulty_collection",
        documents=documents,
        batch_size=1,
        max_workers=2,
    )

    # Despite one failure, function should return total docs processed
    assert total_completed == 2

    # Verify add called 3 times (3 batches)
    assert mock_collection.add.call_count == 3
