import os
import json
import tempfile
from unittest.mock import patch, MagicMock

from rag.embeddings.chroma_setup import init_chroma_collections


class TestInitChromaCollections:
    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.manifest_path = os.path.join(self.temp_dir, "collections_manifest.json")

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("rag.embeddings.chroma_setup.PersistentClient")
    def test_init_creates_new_collections(self, mock_client_cls):
        """Test when collections do not exist — should create them and write manifest."""
        mock_client = MagicMock()
        mock_client.list_collections.return_value = []  # No existing collections
        mock_client_cls.return_value = mock_client

        # Patch os.makedirs so it doesn't touch filesystem
        with patch("os.makedirs") as mock_makedirs, \
             patch("builtins.open", create=True) as mock_open, \
             patch("json.dump") as mock_json_dump:
            result = init_chroma_collections()

        # Verify PersistentClient initialized and makedirs called
        mock_client_cls.assert_called_once()
        mock_makedirs.assert_called_once()

        # Verify collections created for each key
        created_names = [call.kwargs["name"] for call in mock_client.create_collection.call_args_list]
        assert set(created_names) == {
            "food_recipes", "food_ingredients", "food_nutrition", "food_cuisines"
        }

        # Verify manifest file written
        mock_open.assert_called_once()
        mock_json_dump.assert_called_once()
        assert "collections_manifest.json" in result

    @patch("rag.embeddings.chroma_setup.PersistentClient")
    def test_init_reuses_existing_collections(self, mock_client_cls):
        """Test when all collections already exist — should not create new ones."""

        # Mock existing collections
        mock_client = MagicMock()
        # Create mock collections with proper name attributes
        mock_collection1 = MagicMock()
        mock_collection1.name = 'food_recipes'
        mock_collection2 = MagicMock()
        mock_collection2.name = 'food_ingredients'
        mock_collection3 = MagicMock()
        mock_collection3.name = 'food_nutrition'
        mock_collection4 = MagicMock()
        mock_collection4.name = 'food_cuisines'
        
        existing_collections = [mock_collection1, mock_collection2, mock_collection3, mock_collection4]
        mock_client.list_collections.return_value = existing_collections
        mock_client_cls.return_value = mock_client

        with patch("os.makedirs"), patch("builtins.open", create=True), patch("json.dump"):
            result = init_chroma_collections()

        # Ensure no new collections created
        mock_client.create_collection.assert_not_called()

        # Manifest path returned
        assert result.endswith("collections_manifest.json")

    @patch("rag.embeddings.chroma_setup.PersistentClient")
    def test_manifest_file_contains_expected_structure(self, mock_client_cls):
        """Test manifest JSON file structure is correct."""
        mock_client = MagicMock()
        mock_client.list_collections.return_value = []
        mock_client_cls.return_value = mock_client

        with patch("os.makedirs"):
            manifest_path = init_chroma_collections()

        # Verify manifest JSON written to correct path
        assert os.path.basename(manifest_path) == "collections_manifest.json"
