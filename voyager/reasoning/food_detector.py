from typing import Optional, Tuple
from voyager.state.analysis_models import ImageAnalysisResult
from utils.logger import get_logger
from utils.llm_registry import llm_registry

logger = get_logger(__name__)

class FoodDetector:
    """Detects if an image contains food and classifies food type."""

    def __init__(self):
        self.llm_retrieval = llm_registry.get_retrieval_llm()
        self.food_keywords = {
            'high_confidence': [
                'pizza', 'burger', 'sushi', 'pasta', 'salad', 'sandwich', 'steak',
                'chicken', 'fish', 'rice', 'noodles', 'soup', 'taco', 'burrito',
                'cake', 'bread', 'cookie', 'ice cream', 'fruit', 'vegetable'
            ],
            'medium_confidence': [
                'plate', 'bowl', 'fork', 'knife', 'spoon', 'table', 'restaurant',
                'kitchen', 'dining', 'meal', 'food', 'dish', 'cuisine'
            ]
        }
    
    def detect_food(self, image_analysis: ImageAnalysisResult) -> Tuple[bool, float, Optional[str]]:
        """Determine if image contains food and confidence score."""
        if not image_analysis or not image_analysis.detected_objects:
            return False, 0.0, None

        desc = (image_analysis.description or "").lower()
        objs = [o.lower() for o in image_analysis.detected_objects]
        high = sum(1 for k in self.food_keywords["high_confidence"] if k in desc or any(k in o for o in objs))
        med = sum(1 for k in self.food_keywords["medium_confidence"] if k in desc or any(k in o for o in objs))

        confidence = high * 0.7 + med * 0.3
        is_food = confidence > 0.5

        food_type = None
        if is_food:
            prompt = (
                "You are a food recognition assistant.\n"
                f"Description: {image_analysis.description}\n"
                f"Objects: {', '.join(image_analysis.detected_objects)}\n"
                f"Scene context: {image_analysis.scene_context}\n"
                "Identify the type of food or cuisine concisely (e.g., 'Japanese ramen', 'pasta dish')."
            )
            try:
                response = self.llm_retrieval.invoke(prompt)
                if isinstance(response, str):
                    food_type = response.strip()
                elif hasattr(response, "content"):
                    food_type = str(response.content).strip()
            except Exception as e:
                logger.error(f"Food type reasoning failed: {e}")

        logger.info(f"Food detection: {is_food}, confidence={confidence:.2f}, type={food_type}")
        return is_food, confidence, food_type

    
