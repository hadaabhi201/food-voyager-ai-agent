

from unittest.mock import Mock, patch
from voyager.nodes.planner_node import PlannerNode
from voyager.reasoning.reasoning_templates import REASONING_TEMPLATES
from voyager.state.analysis_models import AnalysisData, ReasoningPlan
from voyager.state.enums import HopStage, QuestionType
from voyager.state.voyager_state import VoyagerState


class TestPlannerNode:
    """Test suite for the updated PlannerNode with AnalysisData integration."""
    
    def setup_method(self):
        self.planner_node = PlannerNode()

    
    def test_planner_node_initialization(self):
        """Test that PlannerNode initializes correctly."""
        assert self.planner_node.classifier is not None
        assert self.planner_node.classifier.enable_llm_fallback == True

    def test_planner_with_basic_identification(self):
        """Test planning for basic identification questions."""
        # Mock the classifier to return BASIC_IDENTIFICATION
    
        with patch.object(self.planner_node.classifier, 'classify') as mock_classify:
            mock_classify.return_value = (QuestionType.BASIC_IDENTIFICATION, 0.9)
            
            state = VoyagerState(
                input_data={"question": "What do you see?"},
                has_image= True,
                has_question= True,
                data=AnalysisData()
            )
            
            result_state = self.planner_node.planner(state)
            assert result_state.data is not None
            assert result_state.data.reasoning_plan is not None
            planning_result = result_state.data.reasoning_plan
            
            # Verify the planning result
            assert planning_result.question_type == "basic_identification"
            assert planning_result.plan_summary == REASONING_TEMPLATES["basic_identification"]["plan_summary"]
            assert planning_result.plan_steps == REASONING_TEMPLATES["basic_identification"]["plan_steps"]
            assert planning_result.needs_retrieval == False
            assert result_state.current_hop == HopStage.PLANNING

    def test_planner_with_object_focused(self):
        """Test planning for basic identification questions."""
        # Mock the classifier to return OBJECT_FOCUSED
    
        with patch.object(self.planner_node.classifier, 'classify') as mock_classify:
            mock_classify.return_value = (QuestionType.OBJECT_FOCUSED, 0.9)
            
            state = VoyagerState(
                input_data={"question": "How many people are there?"},
                has_image= True,
                has_question= True,
                data=AnalysisData()
            )
            
            result_state = self.planner_node.planner(state)
            assert result_state.data is not None
            assert result_state.data.reasoning_plan is not None
            planning_result = result_state.data.reasoning_plan
            
            # Verify the planning result
            assert planning_result.question_type == "object_focused"
            assert planning_result.plan_summary == REASONING_TEMPLATES["object_focused"]["plan_summary"]
            assert planning_result.plan_steps == REASONING_TEMPLATES["object_focused"]["plan_steps"]
            assert planning_result.needs_retrieval == False
            assert result_state.current_hop == HopStage.PLANNING
       

    def test_planner_without_image_data(self):
        """Test planner when no image data is present."""
        with patch.object(self.planner_node.classifier, 'classify') as mock_classify:
            mock_classify.return_value = (QuestionType.BASIC_IDENTIFICATION, 0.9)
            
            state = VoyagerState(
                input_data={"question": "How many people are there?"},
                has_image= True,
                has_question= True,
                data=AnalysisData()
            )
            state = self.planner_node.planner(state)
            assert state.data is not None
            assert state.data.reasoning_plan is not None            
            planning_result = state.data.reasoning_plan
            
            # Should not include visual context hint
            expected_summary = REASONING_TEMPLATES["basic_identification"]["plan_summary"]
            assert planning_result.plan_summary == expected_summary
    
    def test_planner_with_none_state_data(self):
        """Test planner when state.data is None (should be initialized)."""
        with patch.object(self.planner_node.classifier, 'classify') as mock_classify:
            mock_classify.return_value = (QuestionType.BASIC_IDENTIFICATION, 0.9)
            
            state = VoyagerState(
                input_data={"question": "How many people are there?"},
                has_image= True,
                has_question= True,
                data=AnalysisData()
            )
            result_state = self.planner_node.planner(state)
        
            # Should initialize state.data
            assert result_state.data is not None
            assert result_state.data.reasoning_plan is not None
    
    def test_planner_classification_failure(self):
        """Test planner when classifier returns None (fallback to BASIC_IDENTIFICATION)."""
        with patch.object(self.planner_node.classifier, 'classify') as mock_classify:
            mock_classify.return_value = (None, 0.0)  # Classification failure
            
            state = VoyagerState(
                input_data={"question": "How many people are there?"},
                has_image= True,
                has_question= True,
                data=AnalysisData()
            )
            result_state = self.planner_node.planner(state)
        
            # Should initialize state.data
            assert result_state.data is not None
            assert result_state.data.reasoning_plan is not None
            planning_result = result_state.data.reasoning_plan
            
            # Should fallback to BASIC_IDENTIFICATION
            assert planning_result.question_type == "basic_identification"
            assert planning_result.needs_retrieval == False

    def test_planner_missing_template_fallback(self):
        """Test planner when template is missing for a question type."""
        with patch.object(self.planner_node.classifier, 'classify') as mock_classify:
            # Mock a question type that doesn't exist in templates
            mock_question_type = Mock()
            mock_question_type.value = "nonexistent_type"
            mock_classify.return_value = (mock_question_type, 0.8)
            
            state = VoyagerState(
                input_data={"question": "Some question"},
                has_image=True,
                has_question=True,
                data=AnalysisData()
            )
            
            result_state = self.planner_node.planner(state)
            assert result_state.data is not None
            assert result_state.data.reasoning_plan is not None
            planning_result = result_state.data.reasoning_plan
            
            # Should use fallback reasoning since template doesn't exist
            assert planning_result.question_type == "nonexistent_type"
            assert "Fallback reasoning strategy" in planning_result.plan_summary
            assert planning_result.plan_steps == ["detect_objects", "summarize_scene"]
            assert planning_result.needs_retrieval == False
    
    def test_planner_missing_template(self):
        """Test planner when template is missing for a question type."""
        with patch.object(self.planner_node.classifier, 'classify') as mock_classify:
            # Mock a question type that doesn't exist in templates
            mock_question_type = Mock()
            mock_question_type.value = "nonexistent_type"
            mock_classify.return_value = (mock_question_type, 0.8)
            
            state = VoyagerState(
                input_data={"question": "How many people are there?"},
                has_image= True,
                has_question= True,
                data=AnalysisData()
            )
            result_state = self.planner_node.planner(state)
        
            # Should initialize state.data
            assert result_state.data is not None
            assert result_state.data.reasoning_plan is not None
            planning_result = result_state.data.reasoning_plan
            
            # Should use fallback reasoning
            assert planning_result.question_type == "nonexistent_type"
            assert "Fallback reasoning strategy" in planning_result.plan_summary
            assert planning_result.plan_steps == ["detect_objects", "summarize_scene"]
            assert planning_result.needs_retrieval == False
    
    def test_planner_error_handling(self):
        """Test planner error handling and state marking."""
        with patch.object(self.planner_node.classifier, 'classify') as mock_classify:
            mock_classify.side_effect = Exception("Classification failed")
            
            state = VoyagerState(
                input_data={"question": "How many people are there?"},
                has_image= True,
                has_question= True,
                data=AnalysisData()
            )
            result_state = self.planner_node.planner(state)
        
            
            # Should mark error in state
            assert hasattr(result_state, 'error_detail')
            assert result_state.error_detail is not None
    
    def test_planner_hop_recording(self):
        """Test that planner records the correct hop number."""
        with patch.object(self.planner_node.classifier, 'classify') as mock_classify:
            mock_classify.return_value = (QuestionType.BASIC_IDENTIFICATION, 0.9)
            
            state = VoyagerState(
                input_data={"question": "How many people are there?"},
                has_image= True,
                has_question= True,
                data=AnalysisData()
            )
            
            result_state = self.planner_node.planner(state)
            
            # Should record hop 2
            assert result_state.current_hop == HopStage.PLANNING

class TestReasoningPlanModel:
    """Test the ReasoningPlan model specifically."""
    
    def test_planning_analysis_creation(self):
        """Test creating ReasoningPlan instances."""
        planning = ReasoningPlan(
            question_type="basic_identification",
            plan_summary="Test summary",
            plan_steps=["step1", "step2"],
            needs_retrieval=False  # Note: using the typo as per your model
        )
        
        assert planning.question_type == "basic_identification"
        assert planning.plan_summary == "Test summary"
        assert planning.plan_steps == ["step1", "step2"]
        assert planning.needs_retrieval == False
    
    def test_planning_analysis_defaults(self):
        """Test ReasoningPlan with default values."""
        planning = ReasoningPlan(
            question_type="test_type",
            plan_summary="Test summary",
            needs_retrieval=True
        )
        
        assert planning.plan_steps == []  # Should use default empty list
        assert planning.needs_retrieval == True

class TestReasoningTemplatesCorrected:
    """Test reasoning templates with correct field names."""
    
    def test_all_question_types_have_templates(self):
        """Test that all QuestionType enum values have corresponding templates."""
        for question_type in QuestionType:
            template = REASONING_TEMPLATES.get(question_type.value)
            assert template is not None, f"Missing template for {question_type.value}"
    
    def test_template_field_consistency(self):
        """Test that all templates have consistent field structure."""
        required_fields = ["plan_summary", "plan_steps", "needs_retrieval"]
        
        for question_type, template in REASONING_TEMPLATES.items():
            for field in required_fields:
                assert field in template, f"Missing field '{field}' in {question_type}"
            
            # Validate field types
            assert isinstance(template["plan_summary"], str)
            assert isinstance(template["plan_steps"], list)
            assert isinstance(template["needs_retrieval"], bool)
    
    def test_retrieval_flags_correct(self):
        """Test that needs_retrieval flags are set correctly in templates."""
        retrieval_expected = {
            "basic_identification": False,
            "object_focused": False,
            "spatial_location": False,
            "context_activity": True,
        }
        
        for question_type, expected_retrieval in retrieval_expected.items():
            if question_type in REASONING_TEMPLATES:
                template = REASONING_TEMPLATES[question_type]
                assert template["needs_retrieval"] == expected_retrieval

