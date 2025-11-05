import os
import tempfile
import pytest
from unittest.mock import patch, MagicMock
from rag.data_sources import data_manager


class TestPrepareAllDatasetsBasic:
    """Basic unit tests for prepare_all_datasets() and is_file_valid()."""

    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_is_file_valid_basic(self):
        """Check file and folder validation logic."""
        # Non-existent
        assert not data_manager.is_file_valid("/nonexistent")

        # Empty file
        empty_file = os.path.join(self.temp_dir, "empty.json")
        open(empty_file, "w").close()
        assert not data_manager.is_file_valid(empty_file)

        # Non-empty file
        valid_file = os.path.join(self.temp_dir, "valid.json")
        with open(valid_file, "w") as f:
            f.write("abc" * 500)  # > 1024 bytes
        assert data_manager.is_file_valid(valid_file)

        # Folder with files
        folder = os.path.join(self.temp_dir, "folder")
        os.makedirs(folder)
        with open(os.path.join(folder, "file.txt"), "w") as f:
            f.write("dummy")
        assert data_manager.is_file_valid(folder)

    @patch("rag.data_sources.data_manager.load_kaggle_recipes", return_value="path_kaggle")
    @patch("rag.data_sources.data_manager.load_usda_foundation", return_value="path_usda")
    @patch("rag.data_sources.data_manager.load_cuisine_data", return_value="path_cuisine")
    @patch("rag.data_sources.data_manager.hf_login", return_value=None)
    def test_prepare_all_datasets_downloads_when_missing(
        self, mock_hf, mock_cuisine, mock_usda, mock_kaggle
    ):
        """Run pipeline when datasets are missing and ensure parallel execution occurs."""
        # Fake config that points to empty temp folder
        fake_configs = {
            "Kaggle Recipes": {"folder": self.temp_dir, "filename": "kaggle.json"},
            "USDA Nutrition": {"folder": self.temp_dir, "filename": "usda.json"},
            "World Cuisines": {"folder": self.temp_dir, "filename": "cuisine.json"},
        }

        with patch.dict(data_manager.DATASET_CONFIGS, fake_configs, clear=True):
            results = data_manager.prepare_all_datasets()

        # Verify that all download functions were called once
        mock_kaggle.assert_called_once()
        mock_usda.assert_called_once()
        mock_cuisine.assert_called_once()

        # Ensure all results returned
        assert set(results.keys()) == {"Kaggle Recipes", "USDA Nutrition", "World Cuisines"}
        assert all("path_" in v for v in results.values())

    @patch("rag.data_sources.data_manager.load_kaggle_recipes")
    @patch("rag.data_sources.data_manager.load_usda_foundation")
    @patch("rag.data_sources.data_manager.load_cuisine_data")
    @patch("rag.data_sources.data_manager.hf_login", return_value=None)
    def test_prepare_all_datasets_skips_when_existing(
        self, _mock_hf, mock_cuisine, mock_usda, mock_kaggle
    ):
        """Ensure it skips downloads when files already exist."""
        fake_configs = {
            "Kaggle Recipes": {"folder": self.temp_dir, "filename": "kaggle.json"},
            "USDA Nutrition": {"folder": self.temp_dir, "filename": "usda.json"},
            "World Cuisines": {"folder": self.temp_dir, "filename": "cuisine.json"},
        }

        # Create dummy valid files (> 1KB)
        for fname in ["kaggle.json", "usda.json", "cuisine.json"]:
            with open(os.path.join(self.temp_dir, fname), "w") as f:
                f.write("x" * 2000)

        with patch.dict(data_manager.DATASET_CONFIGS, fake_configs, clear=True):
            results = data_manager.prepare_all_datasets()

        # Verify no loader functions called
        mock_kaggle.assert_not_called()
        mock_usda.assert_not_called()
        mock_cuisine.assert_not_called()

        # Verify all results show "Already exists"
        assert all(v == "Already exists" for v in results.values())

