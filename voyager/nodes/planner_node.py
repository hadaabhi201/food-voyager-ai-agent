from voyager.reasoning.question_classifier import QuestionClassifier
from voyager.reasoning.reasoning_templates import REASONING_TEMPLATES
from voyager.reasoning.food_detector import FoodDetector
from voyager.state.analysis_models import ReasoningPlan
from voyager.state.enums import HopStage, QuestionType
from voyager.state.voyager_state import VoyagerState
from voyager.state.analysis_models import AnalysisData
from utils.logger import get_logger

logger = get_logger(__name__)


class PlannerNode:
    """
    PlannerNode defines reasoning strategy based on the question type and visual context.
    Uses the QuestionClassifier to determine the reasoning template dynamically.
    """

    def __init__(self):
        # Classifier with LLM fallback for unseen question phrasing
        self.classifier = QuestionClassifier(enable_llm_fallback=True)
        self.food_detector = FoodDetector()
        logger.info("PlannerNode initialized with classifier and reasoning templates")

    def planner(self, state: VoyagerState) -> VoyagerState:
        try:
            state.record_hop(HopStage.PLANNING)
            question = (state.input_data or {}).get("question", "")
            logger.info(f"Quesiton:{question}")
            image_data = getattr(state.data, "image_analysis", None)

            # Detect if image contains food
            is_food_image = False
            food_confidence = 0.0
            if image_data:
                is_food_image, food_confidence, food_type = self.food_detector.detect_food(image_data)
                logger.info(f"Food detection: {is_food_image} (confidence: {food_confidence:.2f})")
                image_data.confidence = food_confidence
                image_data.food_type = food_type

            qtype, confidence = self.classifier.classify(question, is_food_image)
            if not qtype:
                logger.warning("Could not classify question. Defaulting to BASIC_IDENTIFICATION.")
                qtype = QuestionType.BASIC_IDENTIFICATION

            logger.info(f"Question classified as '{qtype.value}' (confidence={confidence:.2f})")
            
            template = REASONING_TEMPLATES.get(qtype.value)
            if not template:
                logger.warning(f"No template found for {qtype.value}. Using fallback reasoning.")
                planning_result = ReasoningPlan(
                    question_type=qtype.value,
                    plan_summary="Fallback reasoning strategy: generic image understanding.",
                    plan_steps=["detect_objects", "summarize_scene"],
                    needs_retrieval=False,
                )
            else:
                planning_result = ReasoningPlan(
                    question_type=qtype.value,
                    plan_summary=template["plan_summary"],
                    plan_steps=template["plan_steps"],
                    needs_retrieval=template.get("needs_retrieval", False),
                )
                      
            if state.data is None:
                    state.data = AnalysisData()
            state.data.reasoning_plan = planning_result

            logger.info(f"PlannerNode completed with plan: {planning_result.plan_summary}")
            logger.info(f"Steps: {planning_result.plan_steps}")
                
        except Exception as e:
            logger.error(f"PlannerNode failed: {e}")
            state.mark_error(HopStage.PLANNING, e)

        return state