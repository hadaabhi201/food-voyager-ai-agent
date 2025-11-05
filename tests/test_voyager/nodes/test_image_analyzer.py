

from unittest.mock import Mock, patch
import pytest
from PIL import Image

from voyager.nodes.image_analyzer import ImageAnalyzer
from voyager.state.analysis_models import AnalysisData
from voyager.state.enums import ErrorType, HopStage, ProcessingPath
from voyager.state.voyager_state import VoyagerState


class TestImageAnalyzer:
    """Test suite for ImageAnalyzer node functionality."""

    @pytest.fixture
    def image_analyzer(self):
        """Create an ImageAnalyzer instance with mocked Moondream."""
        with patch('voyager.nodes.image_analyzer.md') as mock_md:
            mock_vl = Mock()
            mock_md.vl.return_value = mock_vl
            analyzer = ImageAnalyzer()
            analyzer.model = mock_vl  # Use the mock model
            return analyzer
    
    
    @pytest.fixture
    def base_state(self):
        """Create a base VoyagerState for testing."""
        return VoyagerState(
            input_data={"image": "test_image.jpg", "question": "What do you see?"},
            has_image=True,
            has_question=True,
            processing_path=ProcessingPath.IMAGE_QUESTION
        )
        
    @pytest.fixture
    def mock_image_path(self, tmp_path):
        """Create a temporary test image file."""
        image_path = tmp_path / "test_image.jpg"
        image_path.write_bytes(b"fake image data")
        return str(image_path)
    
    @pytest.fixture
    def mock_pil_image(self):
        """Create a mock of PIL image object."""
        mock_image = Mock(spec = Image.Image)
        return mock_image
    
    @pytest.fixture
    def mock_moondream_responses(self):
        """Create mock Moondream API responses."""
        return {
            "caption": {"answer": "A beautiful sunset over mountains"},
            "objects": {"answer": "sun, mountain, clouds, trees"},
            "context": {"answer": "Peaceful natural landscape at dusk"}
        }
    
    def test_image_analyzer_initialization(self, image_analyzer):
        """Test that image analyzer initializes correctly."""
        assert image_analyzer is not None
        assert hasattr(image_analyzer, 'model')
        assert hasattr(image_analyzer, '_extract_answer')

    @patch('voyager.nodes.image_analyzer.Image.open')
    def test_analyze_image_success(self, mock_image_open, image_analyzer, base_state, mock_image_path, mock_moondream_responses, mock_pil_image):
        """Test successful image analysis with all components."""
        # Arrange
        base_state.input_data["image"] = mock_image_path
        mock_image_open.return_value = mock_pil_image
        
        # Mock the model queries
        image_analyzer.model.query.side_effect = [
            mock_moondream_responses["caption"],
            mock_moondream_responses["objects"], 
            mock_moondream_responses["context"]
        ]

        # Act
        result_state = image_analyzer.analyze_image(base_state)

        # Assert
        assert result_state.data is not None
        assert result_state.data.image_analysis is not None
        
        analysis = result_state.data.image_analysis
        assert analysis.description == "A beautiful sunset over mountains"
        assert analysis.detected_objects == ["sun", "mountain", "clouds", "trees"]
        assert analysis.scene_context == "Peaceful natural landscape at dusk"
        assert analysis.confidence == 0.9
        assert result_state.hops_executed == [HopStage.IMAGE_ANALYSIS]
        assert not result_state.error_detail

        # Verify Image.open was called with correct path
        mock_image_open.assert_called_once_with(mock_image_path)

        # Verify model was called with correct queries and image
        assert image_analyzer.model.query.call_count == 3
        calls = image_analyzer.model.query.call_args_list
        assert calls[0][0][0] == mock_pil_image  # First arg should be the PIL image
        assert "Describe this image in one sentence" in calls[0][0][1]
        assert "List the main visible objects" in calls[1][0][1]
        assert "What does the scene represent" in calls[2][0][1]

    def test_analyze_image_missing_path(self, image_analyzer, base_state):
        """Test image analysis with missing image path."""
        # Arrange
        base_state.input_data["image"] = None

        # Act
        result_state = image_analyzer.analyze_image(base_state)

        # Assert
        assert result_state.error_detail is not None
        assert result_state.failed_hop == HopStage.IMAGE_ANALYSIS
        assert result_state.error_detail.error_type == ErrorType.PROCESSING_ERROR
        assert "image not found" in result_state.error_detail.message.lower()

    def test_analyze_image_nonexistent_path(self, image_analyzer, base_state):
        """Test image analysis with non-existent image path."""
        # Arrange
        base_state.input_data["image"] = "/path/to/nonexistent/image.jpg"

        # Act
        result_state = image_analyzer.analyze_image(base_state)

        # Assert
        assert result_state.error_detail is not None
        assert result_state.failed_hop == HopStage.IMAGE_ANALYSIS
        assert "not found" in result_state.error_detail.message.lower()

    @patch('voyager.nodes.image_analyzer.Image.open')
    def test_analyze_image_partial_responses(self, mock_image_open, image_analyzer, base_state, mock_image_path, mock_pil_image):
        """Test image analysis with partial Moondream responses."""
        # Arrange
        base_state.input_data["image"] = mock_image_path
        mock_image_open.return_value = mock_pil_image
        
        # Mock partial responses (empty objects list)
        image_analyzer.model.query.side_effect = [
            {"answer": "A beautiful sunset"},
            {"answer": ""},  # Empty objects
            {"answer": "Natural landscape"}
        ]

        # Act
        result_state = image_analyzer.analyze_image(base_state)

        # Assert
        assert result_state.data.image_analysis is not None
        analysis = result_state.data.image_analysis
        assert analysis.description == "A beautiful sunset"
        assert analysis.detected_objects == []  # Empty list due to empty response
        assert analysis.scene_context == "Natural landscape"
        assert analysis.confidence == 0.6  # Lower confidence due to missing objects

    @patch('voyager.nodes.image_analyzer.Image.open')
    def test_analyze_image_moondream_failure(self, mock_image_open, image_analyzer, base_state, mock_image_path, mock_pil_image):
        """Test image analysis when Moondream API fails."""
        # Arrange
        base_state.input_data["image"] = mock_image_path
        mock_image_open.return_value = mock_pil_image
        image_analyzer.model.query.side_effect = Exception("Moondream API timeout")

        # Act
        result_state = image_analyzer.analyze_image(base_state)

        # Assert
        assert result_state.error_detail is not None
        assert result_state.failed_hop == HopStage.IMAGE_ANALYSIS
        assert "timeout" in result_state.error_detail.message.lower()

    @patch('voyager.nodes.image_analyzer.Image.open')
    def test_analyze_image_with_existing_data(self, mock_image_open, image_analyzer, base_state, mock_image_path, mock_moondream_responses, mock_pil_image):
        """Test image analysis when state already has some data."""
        # Arrange
        base_state.input_data["image"] = mock_image_path
        base_state.data = AnalysisData()  # Pre-existing data
        mock_image_open.return_value = mock_pil_image
        
        image_analyzer.model.query.side_effect = [
            mock_moondream_responses["caption"],
            mock_moondream_responses["objects"],
            mock_moondream_responses["context"]
        ]

        # Act
        result_state = image_analyzer.analyze_image(base_state)

        # Assert
        assert result_state.data.image_analysis is not None
        # Should preserve the existing AnalysisData structure
        assert isinstance(result_state.data, AnalysisData)

    @patch('voyager.nodes.image_analyzer.Image.open')
    def test_analyze_image_different_response_formats(self, mock_image_open, image_analyzer, base_state, mock_image_path, mock_pil_image):
        """Test image analysis with different Moondream response formats."""
        # Arrange
        base_state.input_data["image"] = mock_image_path
        mock_image_open.return_value = mock_pil_image
        
        # Mock different response formats
        image_analyzer.model.query.side_effect = [
            "Just a string response",
            {"answer": "object1, object2, object3"},
            {"answer": None}
        ]

        # Act
        result_state = image_analyzer.analyze_image(base_state)

        # Assert
        assert result_state.data.image_analysis is not None
        analysis = result_state.data.image_analysis
        assert analysis.description == "Just a string response"
        assert analysis.detected_objects == ["object1", "object2", "object3"]
        assert analysis.scene_context == None
        assert not result_state.error_detail

    def test_extract_answer_helper_comprehensive(self, image_analyzer):
        """Test the _extract_answer helper method comprehensively."""
        test_cases = [
            ({"answer": "test answer"}, "test answer"),
            ({"answer": None}, None),
            ({"answer": ""}, ""),
            ({"wrong_key": "value"}, ""),
            ("direct string", "direct string"),
            (["list", "response"], "listresponse"),
            (123, "123"),
            (None, "None"),
        ]

        for input_val, expected in test_cases:
            result = image_analyzer._extract_answer(input_val)
            assert result == expected, f"Failed for input: {input_val}"

    @patch('voyager.nodes.image_analyzer.Image.open')
    def test_analyze_image_confidence_calculation(self, mock_image_open, image_analyzer, base_state, mock_image_path, mock_pil_image):
        """Test confidence calculation based on response quality."""
        # Arrange
        base_state.input_data["image"] = mock_image_path
        mock_image_open.return_value = mock_pil_image
        
        test_cases = [
            # (description, objects, expected_confidence)
            ("Good description", ["obj1", "obj2"], 0.9),
            ("", ["obj1", "obj2"], 0.6),  # Empty description
            ("Good description", [], 0.6),  # Empty objects
            ("", [], 0.6),  # Both empty
        ]

        for description, objects, expected_confidence in test_cases:
            # Reset mocks for each test case
            image_analyzer.model.query.reset_mock()
            
            # Mock responses
            image_analyzer.model.query.side_effect = [
                {"answer": description},
                {"answer": ", ".join(objects)},
                {"answer": "context"}
            ]

            # Reset state for each test case
            base_state.data = None
            base_state.error_detail = None

            # Act
            result_state = image_analyzer.analyze_image(base_state)

            # Assert
            assert result_state.data.image_analysis.confidence == expected_confidence

    def test_extract_answer_helper(self, image_analyzer):
        """Test the _extract_answer helper method with various inputs."""
        test_cases = [
            # (input, expected_output)
            ({"answer": "test answer"}, "test answer"),
            ("direct string", "direct string"),
            (["list", "response"], "listresponse"),  # Joined list
            (None, "None"),
            ({"wrong_key": "value"}, ""),  # Missing 'answer' key
            (123, "123"),  # Number
        ]

        for input_val, expected in test_cases:
            result = image_analyzer._extract_answer(input_val)
            assert result == expected, f"Failed for input: {input_val}"

    @patch('voyager.nodes.image_analyzer.Image.open')
    def test_analyze_image_object_parsing(self, mock_image_open, image_analyzer, base_state, mock_image_path, mock_pil_image):
        """Test various object list parsing scenarios."""
        # Arrange
        base_state.input_data["image"] = mock_image_path
        mock_image_open.return_value = mock_pil_image
        
        object_parsing_cases = [
            # (input_string, expected_objects)
            ("car, person, tree", ["car", "person", "tree"]),
            ("car,  person,  tree", ["car", "person", "tree"]),  # Extra spaces
            ("car; person; tree", ["car; person; tree"]),  # Different separator
            ("", []),  # Empty string
            ("   ", []),  # Whitespace only
            ("single_object", ["single_object"]),
        ]

        for input_objects, expected in object_parsing_cases:
            # Reset mocks for each test case
            image_analyzer.model.query.reset_mock()
            
            # Mock responses
            image_analyzer.model.query.side_effect = [
                {"answer": "description"},
                {"answer": input_objects},
                {"answer": "context"}
            ]

            # Reset state for each test case
            base_state.data = None

            # Act
            result_state = image_analyzer.analyze_image(base_state)

            # Assert
            actual_objects = result_state.data.image_analysis.detected_objects
            assert actual_objects == expected

    @patch('voyager.nodes.image_analyzer.Image.open')
    @patch('voyager.nodes.image_analyzer.os.path.exists')
    def test_analyze_image_corrupted_image(self, mock_exists, mock_image_open, image_analyzer, base_state):
        """Test image analysis with corrupted image file."""
        # Arrange
        base_state.input_data["image"] = "corrupted.jpg"
        mock_exists.return_value = True  # File exists, but is corrupted
        mock_image_open.side_effect = Exception("Invalid image format")

        # Act
        result_state = image_analyzer.analyze_image(base_state)

        # Assert
        assert result_state.error_detail is not None
        assert result_state.failed_hop == HopStage.IMAGE_ANALYSIS
        assert "invalid image" in result_state.error_detail.message.lower()

    @patch('voyager.nodes.image_analyzer.Image.open')
    @patch('voyager.nodes.image_analyzer.os.path.exists')
    def test_analyze_image_minimal_input(self, mock_exists, mock_image_open, image_analyzer, mock_pil_image):
        """Test image analysis with minimal input state."""
        # Arrange
        minimal_state = VoyagerState(
            input_data={"image": "test.jpg"},
            has_image=True,
            has_question=False
        )

        mock_exists.return_value = True  # This is the key fix
        mock_image_open.return_value = mock_pil_image
        image_analyzer.model.query.side_effect = [
            {"answer": "test description"},
            {"answer": "object1, object2"},
            {"answer": "test context"}
        ]

        # Act
        result_state = image_analyzer.analyze_image(minimal_state)

        # Assert
        assert result_state.data is not None
        assert result_state.data.image_analysis is not None

    def test_analyze_image_file_not_found(self, image_analyzer, base_state):
        """Test image analysis when file doesn't exist."""
        # Arrange
        base_state.input_data["image"] = "/nonexistent/path/image.jpg"

        # Act
        result_state = image_analyzer.analyze_image(base_state)

        # Assert
        assert result_state.error_detail is not None
        assert result_state.failed_hop == HopStage.IMAGE_ANALYSIS
        assert "image not found" in result_state.error_detail.message.lower()
        assert "invalid path" in result_state.error_detail.message.lower()

    @patch('voyager.nodes.image_analyzer.Image.open')
    @patch('voyager.nodes.image_analyzer.os.path.exists')
    def test_analyze_image_pil_open_failure(self, mock_exists, mock_image_open, image_analyzer, base_state):
        """Test image analysis when PIL.Image.open fails on existing file."""
        # Arrange
        base_state.input_data["image"] = "test.jpg"
        mock_exists.return_value = True  # File exists
        mock_image_open.side_effect = Exception("PIL cannot open image - corrupted file")

        # Act
        result_state = image_analyzer.analyze_image(base_state)

        # Assert
        assert result_state.error_detail is not None
        assert result_state.failed_hop == HopStage.IMAGE_ANALYSIS
        assert "PIL" in result_state.error_detail.message
        assert "corrupted" in result_state.error_detail.message.lower()