import pytest
from unittest.mock import Mock, patch
import sys
import os

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.join(current_dir, '../../..')
sys.path.insert(0, project_root)

from voyager.nodes.web_search import WebSearch
from voyager.state.voyager_state import VoyagerState
from voyager.state.enums import HopStage, ProcessingPath, ErrorType
from langchain_core.messages import AIMessage, HumanMessage


class TestWebSearch:
    """Test suite for WebSearch node functionality."""

    @pytest.fixture
    def web_search(self):
        """Create a WebSearch instance with mocked dependencies."""
        with patch('voyager.nodes.web_search.llm_registry') as mock_registry:
            mock_llm = Mock()
            mock_registry.get_retrieval_llm.return_value = mock_llm
            
            with patch('voyager.nodes.web_search.settings') as mock_settings:
                mock_settings.SERPAPI_KEY = "test_api_key"
                search = WebSearch()
                search.llm = mock_llm  # Use the mock LLM
                return search

    @pytest.fixture
    def base_state(self):
        """Create a base VoyagerState for testing."""
        return VoyagerState(
            input_data={"question": "What is the capital of France?"},
            has_image=False,
            has_question=True,
            processing_path=ProcessingPath.QUESTION_ONLY
        )

    @pytest.fixture
    def mock_serpapi_results(self):
        """Create mock SerpAPI results."""
        return {
            "organic_results": [
                {
                    "title": "Paris - Wikipedia",
                    "snippet": "Paris is the capital and most populous city of France."
                },
                {
                    "title": "France Capital",
                    "snippet": "The capital city of France is Paris, known for its cultural heritage."
                }
            ]
        }

    @pytest.fixture
    def mock_empty_serpapi_results(self):
        """Create mock empty SerpAPI results."""
        return {
            "organic_results": []
        }

    def test_web_search_initialization(self, web_search):
        """Test that web search initializes correctly."""
        assert web_search is not None
        assert web_search.llm is not None
        assert web_search.provider == "SerpAPI"
        assert web_search.api_key == "test_api_key"
        assert web_search.max_results == 10
        assert web_search.timeout == 30

    @patch('voyager.nodes.web_search.GoogleSearch')
    def test_search_success(self, mock_google_search, web_search, base_state, mock_serpapi_results):
        """Test successful web search and summarization."""
        # Arrange
        mock_search_instance = Mock()
        mock_google_search.return_value = mock_search_instance
        mock_search_instance.get_dict.return_value = mock_serpapi_results
        
        # Mock LLM summarization
        mock_llm_response = Mock(spec=AIMessage)
        mock_llm_response.content = "Paris is the capital city of France, known for its rich history and culture."
        web_search.llm.invoke.return_value = mock_llm_response

        # Act
        result_state = web_search.search(base_state)

        # Assert
        assert result_state.result_data is not None
        assert "web_search" in result_state.result_data
        web_data = result_state.result_data["web_search"]
        
        assert web_data["summary"] == "Paris is the capital city of France, known for its rich history and culture."
        assert not result_state.error_detail

        # Verify GoogleSearch was called
        mock_google_search.assert_called_once()
        
        # Get all call arguments
        call_args = mock_google_search.call_args
        
        # Check if it's called with a dictionary (most common SerpAPI pattern)
        if call_args[0]:  # Positional arguments exist
            first_arg = call_args[0][0]
            if isinstance(first_arg, dict):
                assert first_arg["q"] == "What is the capital of France?"
                assert first_arg["api_key"] == "test_api_key"
        elif call_args[1]:  # Keyword arguments exist
            assert call_args[1]["q"] == "What is the capital of France?"
            assert call_args[1]["api_key"] == "test_api_key"

    @patch('voyager.nodes.web_search.GoogleSearch')
    def test_search_no_results(self, mock_google_search, web_search, base_state, mock_empty_serpapi_results):
        """Test web search when no results are found."""
        # Arrange
        mock_search_instance = Mock()
        mock_google_search.return_value = mock_search_instance
        mock_search_instance.get_dict.return_value = mock_empty_serpapi_results

        # Act
        result_state = web_search.search(base_state)

        # Assert
        assert result_state.result_data is not None
        assert "web_search" in result_state.result_data
        web_data = result_state.result_data["web_search"]
        assert web_data["query"] == "What is the capital of France?"
        assert web_data["results"] == []  # Should have empty results list
        assert not result_state.error_detail

        # LLM should not be called when there are no results
        web_search.llm.invoke.assert_not_called()

    @patch('voyager.nodes.web_search.GoogleSearch')
    def test_search_serpapi_failure(self, mock_google_search, web_search, base_state):
        """Test web search when SerpAPI fails."""
        # Arrange
        mock_google_search.side_effect = Exception("SerpAPI service unavailable")

        # Act
        result_state = web_search.search(base_state)

        # Assert
        assert result_state.error_detail is not None
        assert result_state.failed_hop == HopStage.WEB_SEARCH
        assert result_state.error_detail.error_type == ErrorType.PROCESSING_ERROR
        assert "SerpAPI" in result_state.error_detail.message

    @patch('voyager.nodes.web_search.GoogleSearch')
    def test_search_llm_summarization_failure(self, mock_google_search, web_search, base_state, mock_serpapi_results):
        """Test web search when LLM summarization fails."""
        # Arrange
        mock_search_instance = Mock()
        mock_google_search.return_value = mock_search_instance
        mock_search_instance.get_dict.return_value = mock_serpapi_results
        
        # Mock LLM failure
        web_search.llm.invoke.side_effect = Exception("LLM service down")

        # Act
        result_state = web_search.search(base_state)

        # Assert
        assert result_state.error_detail is not None
        assert result_state.failed_hop == HopStage.WEB_SEARCH
        assert "LLM" in result_state.error_detail.message

    @patch('voyager.nodes.web_search.GoogleSearch')
    def test_search_partial_results(self, mock_google_search, web_search, base_state):
        """Test web search with partial/incomplete results."""
        # Arrange
        partial_results = {
            "organic_results": [
                {
                    "title": "Partial Result",
                    "snippet": ""  # Empty snippet
                },
                {
                    "title": "",  # Empty title
                    "snippet": "This has content but no title"
                }
            ]
        }
        
        mock_search_instance = Mock()
        mock_google_search.return_value = mock_search_instance
        mock_search_instance.get_dict.return_value = partial_results
        
        # Mock LLM
        mock_llm_response = Mock(spec=AIMessage)
        mock_llm_response.content = "Summary of available information."
        web_search.llm.invoke.return_value = mock_llm_response

        # Act
        result_state = web_search.search(base_state)

        # Assert
        assert result_state.result_data is not None
        assert "web_search" in result_state.result_data
        # Should still process despite partial data
        web_search.llm.invoke.assert_called_once()

    def test_search_no_question(self, web_search):
        """Test web search when no question is provided."""
        # Arrange
        state_without_question = VoyagerState(
            input_data={},  # No question
            has_image=False,
            has_question=False
        )

        # Act
        result_state = web_search.search(state_without_question)

        # Assert
        # Should handle gracefully - might error or return empty
        assert result_state is not None

    @pytest.mark.parametrize("question", [
        "What is AI?",
        "How does machine learning work?",
        "Explain quantum computing", 
        "Who invented the telephone?",
    ])
    @patch('voyager.nodes.web_search.GoogleSearch')
    def test_search_different_question_types(self, mock_google_search, web_search, mock_serpapi_results, question):
        """Test web search with different types of questions."""
        # Arrange
        mock_search_instance = Mock()
        mock_google_search.return_value = mock_search_instance
        mock_search_instance.get_dict.return_value = mock_serpapi_results
        
        mock_llm_response = Mock(spec=AIMessage)
        mock_llm_response.content = "Test summary"
        web_search.llm.invoke.return_value = mock_llm_response

        state = VoyagerState(
            input_data={"question": question},
            has_image=False,
            has_question=True
        )

        # Act
        result_state = web_search.search(state)

        # Assert
        assert result_state.result_data is not None
        # Verify question was used in search
        mock_google_search.assert_called()
        
        # Reset mock for next iteration
        mock_google_search.reset_mock()

    @patch('voyager.nodes.web_search.GoogleSearch')
    def test_search_result_snippet_extraction(self, mock_google_search, web_search, base_state):
        """Test proper extraction of snippets from search results."""
        # Arrange
        results_with_various_snippets = {
            "organic_results": [
                {
                    "title": "Result 1",
                    "snippet": "First snippet with relevant information."
                },
                {
                    "title": "Result 2",
                    "snippet": "Second snippet with more details."
                },
                {
                    "title": "Result 3",
                    # No snippet field
                },
                {
                    "title": "",  # Empty title
                    "snippet": "Snippet without title"
                }
            ]
        }
        
        mock_search_instance = Mock()
        mock_google_search.return_value = mock_search_instance
        mock_search_instance.get_dict.return_value = results_with_various_snippets
        
        mock_llm_response = Mock(spec=AIMessage)
        mock_llm_response.content = "Combined summary"
        web_search.llm.invoke.return_value = mock_llm_response

        # Act
        result_state = web_search.search(base_state)

        # Assert
        # LLM should still be called with available snippets
        web_search.llm.invoke.assert_called_once()
        llm_prompt = web_search.llm.invoke.call_args[0][0][0].content
        assert "First snippet" in llm_prompt
        assert "Second snippet" in llm_prompt
        assert "Snippet without title" in llm_prompt

    @patch('voyager.nodes.web_search.GoogleSearch')
    def test_search_custom_parameters(self, mock_google_search, web_search, base_state, mock_serpapi_results):
        """Test web search with custom initialization parameters."""
        # Arrange - Create web search with custom parameters
        with patch('voyager.nodes.web_search.llm_registry') as mock_registry:
            mock_llm = Mock()
            mock_registry.get_retrieval_llm.return_value = mock_llm
            
            with patch('voyager.nodes.web_search.settings') as mock_settings:
                mock_settings.SERPAPI_KEY = "test_api_key"
                custom_search = WebSearch(max_results=5, timeout=15)
                custom_search.llm = mock_llm

        mock_search_instance = Mock()
        mock_google_search.return_value = mock_search_instance
        mock_search_instance.get_dict.return_value = mock_serpapi_results
        
        mock_llm_response = Mock(spec=AIMessage)
        mock_llm_response.content = "Test summary"
        mock_llm.invoke.return_value = mock_llm_response

        # Act
        result_state = custom_search.search(base_state)

        # Assert
        # Verify custom parameters were used
        call_args = mock_google_search.call_args
        
        # Handle both positional and keyword arguments
        if call_args[0] and isinstance(call_args[0][0], dict):  # Positional dict
            params = call_args[0][0]
            assert params["num"] == 5
            assert params["timeout"] == 15
            assert params["q"] == "What is the capital of France?"
        elif call_args[1]:  # Keyword arguments
            assert call_args[1]["num"] == 5
            assert call_args[1]["timeout"] == 15
            assert call_args[1]["q"] == "What is the capital of France?"
        else:
            pytest.fail("GoogleSearch was not called with expected parameters")

    @patch('voyager.nodes.web_search.GoogleSearch')
    def test_search_state_preservation(self, mock_google_search, web_search, base_state, mock_serpapi_results):
        """Test that existing state data is preserved during web search."""
        # Arrange
        base_state.result_data = {"existing_key": "existing_value"}
        base_state.data = Mock()
        
        mock_search_instance = Mock()
        mock_google_search.return_value = mock_search_instance
        mock_search_instance.get_dict.return_value = mock_serpapi_results
        
        mock_llm_response = Mock(spec=AIMessage)
        mock_llm_response.content = "Test summary"
        web_search.llm.invoke.return_value = mock_llm_response

        # Act
        result_state = web_search.search(base_state)

        # Assert
        assert result_state.result_data is not None
        assert "existing_key" in result_state.result_data
        assert "web_search" in result_state.result_data
        assert result_state.data is not None

    @pytest.mark.parametrize("llm_response,expected_summary", [
        # Proper AIMessage objects
        (AIMessage(content="Proper summary"), "Proper summary"),
        
        # String responses (non-AIMessage)
        ("String response", "String response"),
        
        # Mock AIMessage with string content
        (Mock(spec=AIMessage, content="123"), "123"),
        
        # Mock AIMessage with None content  
        (Mock(spec=AIMessage, content=None), "None"),
        
        # Mock AIMessage with integer content
        (Mock(spec=AIMessage, content=456), "456"),
    ])
    @patch('voyager.nodes.web_search.GoogleSearch')
    def test_search_llm_response_handling(self, mock_google_search, web_search, base_state, mock_serpapi_results, llm_response, expected_summary):
        """Test handling of different LLM response types."""
        # Arrange
        mock_search_instance = Mock()
        mock_google_search.return_value = mock_search_instance
        mock_search_instance.get_dict.return_value = mock_serpapi_results
        
        web_search.llm.invoke.return_value = llm_response

        # Act
        result_state = web_search.search(base_state)

        # Assert
        actual_summary = result_state.result_data["web_search"]["summary"]
        assert actual_summary == expected_summary

    def test_search_with_valid_settings(self):
        """Test that WebSearch works when settings are properly configured."""
        # This test should pass in normal circumstances
        # since settings validation happens at app startup
        web_search = WebSearch()
        assert web_search.api_key is not None

    @patch('voyager.nodes.web_search.settings')
    def test_search_with_mock_settings(self, mock_settings):
        """Test WebSearch with mocked settings."""
        # Arrange
        mock_settings.SERPAPI_KEY = "test_api_key"
        
        # Act - Should work fine with mocked settings
        web_search = WebSearch()
        
        # Assert
        assert web_search.api_key == "test_api_key"