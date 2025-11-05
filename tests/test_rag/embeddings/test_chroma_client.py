import pytest
from unittest.mock import patch, MagicMock

from rag.embeddings.chroma_client import get_client, get_collection


class TestChromaClient:
    """Basic unit tests for ChromaDB client functions."""

    @patch('rag.embeddings.chroma_client.chromadb.PersistentClient')
    def test_get_client_singleton(self, mock_client):
        """Test that get_client returns singleton instance."""
        mock_instance = MagicMock()
        mock_client.return_value = mock_instance

        # First call creates client
        client1 = get_client()
        # Second call returns same instance
        client2 = get_client()

        assert client1 == client2
        assert client1 == mock_instance
        mock_client.assert_called_once()

    def test_get_collection(self):
        """Test get_collection calls client with correct parameters."""
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = mock_collection

        result = get_collection(mock_client, "test_collection")

        mock_client.get_or_create_collection.assert_called_once()
        assert result == mock_collection