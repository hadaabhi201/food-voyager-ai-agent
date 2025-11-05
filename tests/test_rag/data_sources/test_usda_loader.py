import os
import io
import zipfile
import tempfile
from unittest.mock import patch, MagicMock

from rag.data_sources.usda_loader import load_usda_foundation


class TestUSDALoader:
    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.test_filename = "usda_foundation.json"

    def teardown_method(self):
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("rag.data_sources.usda_loader.requests.get")
    def test_load_usda_foundation_success(self, mock_get):
        """Test successful download and extraction of USDA dataset."""
        # Create fake JSON file content inside a fake ZIP
        fake_json_name = "foundation_foods.json"
        fake_json_content = b'{"test": "data"}'
        fake_zip_bytes = io.BytesIO()
        with zipfile.ZipFile(fake_zip_bytes, "w") as zf:
            zf.writestr(fake_json_name, fake_json_content)
        fake_zip_bytes.seek(0)

        # Mock HTTP response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = fake_zip_bytes.getvalue()
        mock_get.return_value = mock_response

        # Execute function
        result_path = load_usda_foundation(self.temp_dir, self.test_filename)

        # Validate file creation and content
        assert os.path.exists(result_path)
        with open(result_path, "rb") as f:
            content = f.read()
            assert b'"test": "data"' in content

        # Verify correct URL was used
        mock_get.assert_called_once()
        assert "fdc.nal.usda.gov/fdc-datasets" in mock_get.call_args[0][0]

    @patch("rag.data_sources.usda_loader.requests.get")
    def test_load_usda_foundation_handles_no_json(self, mock_get):
        """Test behavior when no JSON files exist in ZIP."""
        fake_zip_bytes = io.BytesIO()
        with zipfile.ZipFile(fake_zip_bytes, "w") as zf:
            zf.writestr("readme.txt", "info")
        fake_zip_bytes.seek(0)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = fake_zip_bytes.getvalue()
        mock_get.return_value = mock_response

        # Expect FileNotFoundError when JSON is missing
        try:
            load_usda_foundation(self.temp_dir, self.test_filename)
        except FileNotFoundError as e:
            assert "No JSON file found" in str(e)
        else:
            assert False, "Expected FileNotFoundError"

    @patch("rag.data_sources.usda_loader.requests.get")
    def test_load_usda_foundation_http_failure(self, mock_get):
        """Test when HTTP request fails with non-200 status."""
        mock_response = MagicMock()
        mock_response.status_code = 404
        mock_get.return_value = mock_response

        try:
            load_usda_foundation(self.temp_dir, self.test_filename)
        except RuntimeError as e:
            assert "HTTP 404" in str(e)
        else:
            assert False, "Expected RuntimeError"
