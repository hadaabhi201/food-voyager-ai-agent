import re
from typing import Optional, Tuple
from voyager.reasoning.prompts.classification_prompts import ClassificationPrompts
from voyager.state.enums import QuestionType
from utils.llm_registry import llm_registry
from utils.logger import get_logger

logger = get_logger(__name__)

class QuestionClassifier:
    """Classifies questions into types for appropriate processing with LLM fallback."""

    def __init__(self, enable_llm_fallback: bool = True) -> None:
        self.enable_llm_fallback = enable_llm_fallback
        self.llm = None

        # Regex patterns grouped by category
        self.food_patterns = {
            # FOOD PATTERNS
            QuestionType.RECIPE_QUESTION: [
                r"\bhow to (make|cook|prepare)\b",
                r"\brecipe (for|of)\b",
                r"\bcooking (steps|instructions|guide)\b",
                r"\bhow do i (make|cook|prepare)\b",
                r"\bhow long.*\bto (cook|make|prepare|bake|roast|grill)\b",
                r"\bcook time\b",
                r"\bcooking time\b",
                r"\bpreparation time\b",
                r"\bhow much time.*\bto (cook|make|prepare)\b",
                r"\btime.*\bto (cook|make|prepare)\b",
            ],
            QuestionType.INGREDIENT_ANALYSIS: [
                r"\bwhat (ingredients|items)\b",
                r"\bcontains|ingredients|items\b.*\b",
                r"\bmade (from|with)\b",
                r"\bwhat.*(in this|does this have)\b",
                r"\bdoes this contain\b",
            ],
            QuestionType.NUTRITION_QUERY: [
                r"\b(calories|carbs|protein|fat|nutrition|nutrient|healthy|unhealthy)\b",
                r"\bhow many (calories|carbs|fat|protein)\b",
                r"\bnutritional (value|info|information)\b.*\b(food|dish|meal)\b",
                r"\b(is|are)\b.*\b(healthy|unhealthy|good|bad|nutritious|junk food)\b",
                r"\b(calories|carbs|proteins|fat|fats|nutrition|nutrient)\b.*\b(content|amount|value)\b",
                r"\bprotein content\b",
                r"\bwhat is the (nutrition|macronutrient)\b.*\bcontent\b",
            ],
            QuestionType.CUISINE_CONTEXT: [
                r"\bwhat (cuisine|style)\b",
                r"\bwhich country\b.*\b(from|origin|originate)\b",
                r"\bwhere does (this|it)\b.*\b(come from|originate)\b",
                r"\bwhat country is (this|it)\b.*\bfrom\b",
                r"\b(origin|country|originate)\b",
            ],
            QuestionType.FOOD_IDENTIFICATION: [
                r"\bwhat (food|dish|meal)\b.*\bis this\b",
                r"\bidentify (this|the)\b.*\b(food|dish|meal)\b",
                r"\bwhat am i (eating|looking at)\b",
                r"\bname this (dish|food|meal)\b",
                r"\bwhat kind of (food|dish|meal)\b.*\bis this\b",
            ],
        }
        self.patterns= {
            # NON-FOOD PATTERNS
            QuestionType.OBJECT_FOCUSED: [
                r"\bhow many\b",
                r"\bcount\b",
                r"\bnumber of\b",
                r"\bwhat color\b",
                r"\bwhat size\b",
                r"\bis there\b",
                r"\bdescribe the\b",
            ],
            QuestionType.BASIC_IDENTIFICATION: [
                r"\bwhat (do|can) you see\b",
                r"\bdescribe (this|the) image\b",
                r"\bwhat's in (the|this) picture\b",
                r"\bwhat is this\b",
            ],           
        }

        # Optional LLM fallback
        if self.enable_llm_fallback:
            try:
                self.llm = llm_registry.get_retrieval_llm()
                self.prompts = ClassificationPrompts()
                logger.info("LLM fallback model initialized for classification.")
            except Exception as e:
                logger.warning(f"Could not initialize LLM fallback: {e}")
                self.enable_llm_fallback = False

    def classify(self, question: str, is_food_image: bool = False) -> Tuple[Optional[QuestionType], float]:
        """Classify question - if image is food, prioritize food classification."""
        if not question or not question.strip():
            logger.warning("Empty question received for classification.")
            return None, 0.0

        q_lower = question.lower().strip()

        # If image is food, use ALL patterns (food patterns checked first due to dictionary order)
        if is_food_image:
            logger.info("Food image detected - using all food patterns")
            for qtype, regex_list in self.food_patterns.items():
                for pattern in regex_list:
                    if re.search(pattern, q_lower):
                        logger.info(f"Food image: Classified as {qtype.value} (pattern: '{pattern}')")
                        return qtype, 1.0
            
            # If no food pattern matches for food image, default to FOOD_IDENTIFICATION
            logger.info("Food image with no specific food question → FOOD_IDENTIFICATION")
            return QuestionType.FOOD_IDENTIFICATION, 0.8

        # For non-food images, use ONLY object-focused and basic identification patterns
        logger.info("Non-food image - using object/basic patterns only")
        
        # Define which patterns to use for non-food images
        non_food_types = [QuestionType.OBJECT_FOCUSED, QuestionType.BASIC_IDENTIFICATION]
        
        for qtype in non_food_types:
            regex_list = self.patterns.get(qtype, [])
            for pattern in regex_list:
                if re.search(pattern, q_lower):
                    logger.info(f"Non-food image: Classified as {qtype.value} (pattern: '{pattern}')")
                    return qtype, 1.0

        # If no pattern matches for non-food images, use LLM fallback
        if self.enable_llm_fallback and self.llm:
            logger.info("No pattern matched for non-food image - using LLM fallback...")
            qtype = self._fallback_to_llm(question)
            if qtype:
                return qtype, 0.75

        # Final fallback for non-food images
        logger.info("No pattern matched - defaulting to BASIC_IDENTIFICATION")
        return QuestionType.BASIC_IDENTIFICATION, 0.5

    def _fallback_to_llm(self, question: str) -> Optional[QuestionType]:         
        try:
            if not self.llm:
                logger.error("LLM is not initialized")
                return None
                
            logger.info(f"Using LLM fallback for question: '{question}'")
            
            # Build prompt with context if available
            prompt = self.prompts.build_classification_prompt(question)

            response = self.llm.invoke(prompt)
            raw = getattr(response, "content", str(response)).strip().lower()
            for t in QuestionType:
                if t.value in raw:
                    logger.info(f"LLM classified as {t.value}")
                    return t

            logger.warning(f"LLM returned unexpected output: {raw}")
            return None
        except Exception as e:
            logger.error(f"LLM fallback classification failed: {e}")
            return None