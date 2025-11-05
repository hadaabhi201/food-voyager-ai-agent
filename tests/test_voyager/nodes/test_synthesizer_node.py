from unittest.mock import Mock, patch
import pytest

from voyager.nodes.synthesizer_node import Synthesizer
from voyager.state.analysis_models import AnalysisData, ImageAnalysisResult, ReasoningPlan, SynthesisAnalysis
from voyager.state.enums import HopStage, ProcessingPath
from voyager.state.voyager_state import VoyagerState


class TestSynthesizer:
    """Test suite for Synthesizer node functionality."""
    
    @pytest.fixture
    def synthesizer(self):
        """Create a Synthesizer instance with mocked LLM."""
        with patch('voyager.nodes.synthesizer_node.llm_registry') as mock_registry:
            mock_llm = Mock()
            mock_registry.get_reasoning_llm.return_value = mock_llm
            return Synthesizer()
    
    @pytest.fixture
    def base_state(self):
        """Create a base VoyagerState for testing."""
        return VoyagerState(
            input_data={"question": "What do you see in this image?"},
            has_image=True,
            has_question=True,
            processing_path=ProcessingPath.IMAGE_QUESTION
        )

    @pytest.fixture
    def mock_image_analysis(self):
        """Create a mock image analysis result."""
        return ImageAnalysisResult(
            description="A beautiful sunset over mountains",
            detected_objects=["sun", "mountain", "clouds"],
            scene_context="Peaceful natural landscape",
            confidence=0.9
        )
    
    @pytest.fixture
    def mock_reasoning_plan(self):
        """Create a mock reasoning plan."""
        return ReasoningPlan(
            question_type="basic_identification",
            plan_summary="Identify objects and describe scene",
            plan_steps=["detect_objects", "summarize_scene"],
            needs_retrieval=False
        )
    
        
    def test_synthesizer_initialization(self, synthesizer):
        """Test that synthesizer initializes correctly."""
        assert synthesizer.llm is not None
        
        assert hasattr(synthesizer, '_fallback_synthesis')

    def test_synthesize_with_image_only_path(self, base_state, synthesizer, mock_image_analysis):
        """Test synthesis for IMAGE_ONLY processing path."""
        # Arrange
        base_state.processing_path = ProcessingPath.IMAGE_ONLY
        base_state.data = AnalysisData(image_analysis=mock_image_analysis)

        expected_synthesis = SynthesisAnalysis(
            synthesized_context="Detailed image description context",
            final_answer="This image shows a beautiful sunset over mountains with clouds",
            confidence=0.85
        )

        with patch.object(synthesizer.llm, 'invoke') as mock_invoke, \
            patch('voyager.nodes.synthesizer_node.run_synthesis') as mock_run_synthesis:
            
            mock_run_synthesis.return_value = expected_synthesis
            mock_invoke.return_value = Mock(content="Mocked LLM response")

            # Act
            result_state = synthesizer.synthesize(base_state)

            # Assert
            assert result_state.data.synthesis_analysis == expected_synthesis
            assert result_state.hops_executed == [HopStage.SYNTHESIS]
            assert not result_state.error_detail
    
    def test_synthesize_with_image_question_path(self, synthesizer, base_state, 
                                               mock_image_analysis, mock_reasoning_plan):
        """Test synthesis for IMAGE_QUESTION processing path."""
        # Arrange
        base_state.data = AnalysisData(
            image_analysis=mock_image_analysis,
            reasoning_plan=mock_reasoning_plan
        )

        expected_synthesis = SynthesisAnalysis(
            synthesized_context="Combined visual and reasoning context",
            final_answer="The image contains sun, mountain, and clouds in a peaceful landscape",
            confidence=0.88
        )

        with patch('voyager.nodes.synthesizer_node.run_synthesis') as mock_run_synthesis:
            mock_run_synthesis.return_value = expected_synthesis

            # Act
            result_state = synthesizer.synthesize(base_state)

            # Assert
            assert result_state.data.synthesis_analysis == expected_synthesis
            mock_run_synthesis.assert_called_once()

    
    def test_synthesize_no_image_data(self, synthesizer, base_state):
        """Test synthesis when no image data is available."""
        # Arrange
        base_state.data = None

        # Act
        result_state = synthesizer.synthesize(base_state)

        # Assert
        assert result_state.data is None or result_state.data.synthesis_analysis is None
        assert not result_state.error_detail
    
    def test_synthesize_llm_failure_fallback(self, synthesizer, base_state, mock_image_analysis, mock_reasoning_plan):
        """Test fallback behavior when LLM synthesis fails."""
        # Arrange
        base_state.data = AnalysisData(
            image_analysis=mock_image_analysis,
            reasoning_plan=mock_reasoning_plan,
            )

        with patch('voyager.nodes.synthesizer_node.run_synthesis') as mock_run_synthesis:
            mock_run_synthesis.side_effect = Exception("LLM service unavailable")

            # Act
            result_state = synthesizer.synthesize(base_state)

            # Assert - should have error but no synthesis
            assert result_state.error_detail is not None
            assert result_state.failed_hop == HopStage.SYNTHESIS
            assert result_state.error_detail.error_type.value == "processing_error"
            assert result_state.data.synthesis_analysis is None
    
    def test_synthesize_empty_synthesis_fallback(self, synthesizer, base_state, mock_image_analysis, mock_reasoning_plan):
        """Test fallback when synthesis returns empty result."""
        # Arrange
        base_state.data = AnalysisData(
            image_analysis=mock_image_analysis,
            reasoning_plan=mock_reasoning_plan
            )

        with patch('voyager.nodes.synthesizer_node.run_synthesis') as mock_run_synthesis:
            mock_run_synthesis.return_value = SynthesisAnalysis(
                synthesized_context="",
                final_answer="",
                confidence=0.1
            )

            # Act
            result_state = synthesizer.synthesize(base_state)

            # Assert
            assert result_state.data.synthesis_analysis is not None
            assert "trouble processing" in result_state.data.synthesis_analysis.final_answer.lower()

    def test_synthesize_image_question_path_no_plan(self, synthesizer, base_state, mock_image_analysis):
        """Test synthesis for IMAGE_QUESTION path when no reasoning plan exists."""
        # Arrange
        base_state.processing_path = ProcessingPath.IMAGE_QUESTION
        base_state.data = AnalysisData(
            image_analysis=mock_image_analysis,
            reasoning_plan=None  # Explicitly set to None
        )

        # Act
        result_state = synthesizer.synthesize(base_state)

        # Assert
        assert result_state.data.synthesis_analysis is not None
        assert "trouble processing" in result_state.data.synthesis_analysis.final_answer.lower()
        assert not result_state.error_detail  # Should not raise error

    def test_synthesize_with_none_data(self, synthesizer, base_state):
        """Test synthesis when state.data is None initially."""
        # Arrange
        base_state.data = None

        # Act
        result_state = synthesizer.synthesize(base_state)

        # Assert
        assert result_state.data is not None  # Should be initialized
        assert result_state.data.synthesis_analysis is None  # But no synthesis performed
        assert not result_state.error_detail  # Should not error

    def test_fallback_synthesis_method(self, synthesizer, base_state):
        """Test the internal _fallback_synthesis method directly."""
        # Arrange
        base_state.data = None

        # Act
        result_state = synthesizer._fallback_synthesis(base_state)

        # Assert
        assert result_state.data.synthesis_analysis is not None
        fallback = result_state.data.synthesis_analysis
        assert "trouble processing" in fallback.final_answer.lower()
        assert "proper plan" in fallback.synthesized_context
        assert fallback.confidence == 0.1

    def test_synthesize_prompt_building_called(self, synthesizer, base_state, 
                                             mock_image_analysis, mock_reasoning_plan):
        """Test that appropriate prompt builder is called based on processing path."""
        # Arrange
        base_state.data = AnalysisData(
            image_analysis=mock_image_analysis,
            reasoning_plan=mock_reasoning_plan
        )

        with patch('voyager.nodes.synthesizer_node.build_reasoning_prompt') as mock_reasoning_prompt, \
             patch('voyager.nodes.synthesizer_node.run_synthesis') as mock_run_synthesis:
            
            mock_reasoning_prompt.return_value = "test prompt"
            mock_run_synthesis.return_value = SynthesisAnalysis(
                synthesized_context="test",
                final_answer="test",
                confidence=0.9
            )

            # Act
            synthesizer.synthesize(base_state)

            # Assert
            mock_reasoning_prompt.assert_called_once_with(
                base_state.input_data.get("question", ""),
                mock_reasoning_plan,
                mock_image_analysis
            )

    @pytest.mark.parametrize("processing_path,expected_prompt_builder", [
        (ProcessingPath.IMAGE_ONLY, "build_image_only_prompt"),
        (ProcessingPath.IMAGE_QUESTION, "build_reasoning_prompt"),
    ])
    def test_synthesize_different_processing_paths(self, synthesizer, base_state, 
                                                 mock_image_analysis, mock_reasoning_plan,
                                                 processing_path, expected_prompt_builder):
        """Test synthesis with different processing paths."""
        # Arrange
        base_state.processing_path = processing_path
        base_state.data = AnalysisData(
            image_analysis=mock_image_analysis,
            reasoning_plan=mock_reasoning_plan if processing_path == ProcessingPath.IMAGE_QUESTION else None
        )

        with patch(f'voyager.nodes.synthesizer_node.{expected_prompt_builder}') as mock_prompt_builder, \
             patch('voyager.nodes.synthesizer_node.run_synthesis') as mock_run_synthesis:
            
            mock_prompt_builder.return_value = "test prompt"
            mock_run_synthesis.return_value = SynthesisAnalysis(
                synthesized_context="test",
                final_answer="test",
                confidence=0.9
            )

            # Act
            result_state = synthesizer.synthesize(base_state)

            # Assert
            mock_prompt_builder.assert_called_once()
            assert result_state.data.synthesis_analysis is not None
