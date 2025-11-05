import pytest
from unittest.mock import patch, MagicMock

from rag.embeddings.cuisine_ingestor import ingest_cuisine_data


class TestIngestCuisineData:
    """Basic unit tests for cuisine data ingestion."""

    @patch('rag.embeddings.cuisine_ingestor.ingest_documents')
    @patch('rag.embeddings.cuisine_ingestor.process_cuisines')
    @patch('rag.embeddings.cuisine_ingestor.get_client')
    def test_ingest_cuisine_data(self, mock_get_client, mock_process_cuisines, mock_ingest_documents):
        """Test cuisine data ingestion pipeline."""
        # Mock return values
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_docs = [{"id": "doc1", "text": "cuisine data"}]
        mock_process_cuisines.return_value = mock_docs
        mock_ingest_documents.return_value = 5

        result = ingest_cuisine_data("/path/to/cuisine_data.json")

        # Verify pipeline calls
        mock_get_client.assert_called_once()
        mock_process_cuisines.assert_called_once_with("/path/to/cuisine_data.json")
        mock_ingest_documents.assert_called_once_with(mock_client, "food_cuisines", mock_docs)
        assert result is None  # Function returns None, just logs