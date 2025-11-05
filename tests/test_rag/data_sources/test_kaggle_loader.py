import os
import json
import tempfile
from unittest.mock import patch, MagicMock
from datasets import Dataset

from rag.data_sources.kaggle_loader import load_kaggle_recipes


class TestKaggleLoader:
    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.test_filename = "recipes.json"

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("rag.data_sources.kaggle_loader.load_dataset")
    def test_load_kaggle_recipes_creates_file(self, mock_load_dataset):
        """Test that kaggle dataset is downloaded, saved, and returned properly."""
        # Mock dataset
        mock_data = [
            {"id": 1, "name": "Pizza", "ingredients": "Flour, Cheese"},
            {"id": 2, "name": "Sushi", "ingredients": "Rice, Fish"},
        ]
        mock_dataset = MagicMock(spec=Dataset)
        mock_dataset.__iter__.return_value = mock_data
        mock_dataset.__len__.return_value = len(mock_data)
        mock_load_dataset.return_value = mock_dataset

        # Execute function
        result_path = load_kaggle_recipes(self.temp_dir, self.test_filename)

        # Verify correct dataset loaded
        mock_load_dataset.assert_called_once_with("Hieu-Pham/kaggle_food_recipes", split="train")

        # Verify file path and contents
        assert os.path.exists(result_path)
        with open(result_path, "r", encoding="utf-8") as f:
            saved_data = json.load(f)
            assert len(saved_data) == 2
            assert saved_data[0]["name"] == "Pizza"

    @patch("rag.data_sources.kaggle_loader.load_dataset")
    def test_load_kaggle_recipes_handles_empty_dataset(self, mock_load_dataset):
        """Test handling of empty dataset gracefully."""
        mock_dataset = MagicMock(spec=Dataset)
        mock_dataset.__iter__.return_value = []
        mock_dataset.__len__.return_value = 0
        mock_load_dataset.return_value = mock_dataset

        result_path = load_kaggle_recipes(self.temp_dir, self.test_filename)

        # Verify created empty JSON file
        assert os.path.exists(result_path)
        with open(result_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            assert data == []
