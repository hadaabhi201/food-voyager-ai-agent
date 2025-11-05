import pytest
import json
import os
import tempfile
from unittest.mock import patch, MagicMock
from datasets import Dataset

from rag.data_sources.cuisine_loader import load_cuisine_data


class TestCuisineLoader:
    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.test_filename = "test_data.jsonl"

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch('rag.data_sources.cuisine_loader.load_dataset')
    def test_basic_functionality(self, mock_load_dataset):
        """Test basic functionality with mock data."""
        # Mock dataset
        mock_dataset = MagicMock(spec=Dataset)
        mock_dataset.__len__.return_value = 2
        mock_dataset.__iter__.return_value = [
            {
                "name": "Pizza",
                "cuisines": ["Italian"],
                "area": "Europe", 
                "countries": ["Italy"],
                "text_description": "Italian pizza",
                "image1_url": "http://example.com/pizza.jpg"
            },
            {
                "name": "Sushi", 
                "cuisines": ["Japanese"],
                "area": "Asia",
                "countries": ["Japan"],
                "text_description": "Japanese sushi",
                "image1_url": "http://example.com/sushi.jpg"
            }
        ]
        mock_load_dataset.return_value = mock_dataset

        # Execute function
        result_path = load_cuisine_data(self.temp_dir, self.test_filename)

        # Verify results
        expected_path = os.path.join(self.temp_dir, self.test_filename)
        assert result_path == expected_path
        assert os.path.exists(expected_path)

        # Verify file contents
        with open(expected_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            assert len(lines) == 2
            
            record1 = json.loads(lines[0])
            assert record1["name"] == "Pizza"
            assert record1["cuisines"] == ["Italian"]
            assert record1["image_url"] == "http://example.com/pizza.jpg"

    @patch('rag.data_sources.cuisine_loader.load_dataset')
    def test_with_sample_size(self, mock_load_dataset):
        """Test with sample size parameter."""
        mock_dataset = MagicMock(spec=Dataset)
        mock_dataset.__len__.return_value = 100
        
        # Mock the select method to return a smaller dataset
        mock_subset = MagicMock(spec=Dataset)
        mock_subset.__len__.return_value = 5
        mock_subset.__iter__.return_value = [
            {
                "name": f"Food {i}",
                "cuisines": [f"Cuisine {i}"],
                "area": "Test",
                "countries": ["Test"],
                "text_description": f"Description {i}",
                "image1_url": f"http://example.com/{i}.jpg"
            } for i in range(5)
        ]
        mock_dataset.select.return_value = mock_subset
        mock_load_dataset.return_value = mock_dataset

        # Execute with sample size
        result_path = load_cuisine_data(self.temp_dir, self.test_filename, sample_size=5)

        # Verify select was called and file created
        mock_dataset.select.assert_called_once()
        assert os.path.exists(result_path)    
