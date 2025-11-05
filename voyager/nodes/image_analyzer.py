import os
import moondream as md
from PIL import Image
from voyager.state.analysis_models import AnalysisData, ImageAnalysisResult
from voyager.state.voyager_state import VoyagerState
from voyager.state.enums import HopStage, ProcessingPath
from utils.logger import get_logger
from utils.config import settings

logger = get_logger(__name__)

class ImageAnalyzer:
    """
    LangGraph Node: ImageAnalyzer (Moondream-powered)

    Uses Moondream multimodal reasoning to extract structured visual data:
      - caption: one-sentence description
      - objects: list of visible items
      - scene_context: what the image conveys
    """

    def __init__(self):
        api_key = settings.MOONDREAM_API_KEY
        self.model = md.vl(api_key=api_key)
        logger.info("ImageAnalyzer initialized using Moondream API")
    
    def analyze_image(self, state: VoyagerState) -> VoyagerState:
        """Analyze an image: caption, objects, and scene context."""
        try:
            state.record_hop(HopStage.IMAGE_ANALYSIS)
            path = state.processing_path

            if path == ProcessingPath.FOLLOW_UP_QUESTION:
                existing_analysis = getattr(state.data, "image_analysis", None)
                if existing_analysis:
                    logger.info("Using cached image analysis for follow-up question.")
                    return state
                else:
                    logger.warning("No existing image analysis found, falling back to re-analysis.")

            image_path = (
                state.input_data.get("image")
                if state.input_data and "image" in state.input_data
                else None
            )

            if not image_path or not os.path.exists(image_path):
                raise FileNotFoundError("ImageAnalyzer: input image not found or invalid path.")

            logger.info(f"Analyzing image: {image_path}")
            image = Image.open(image_path)

            # --- Moondream Queries ---
            caption_result = self.model.query(image, "Describe this image in one sentence.", reasoning=True)
            objects_result = self.model.query(image, "List the main visible objects, comma-separated.", reasoning=True)
            context_result = self.model.query(image, "What does the scene represent or suggest?", reasoning=True)

            # --- Normalize outputs ---
            caption = self._extract_answer(caption_result)
            raw_objects = self._extract_answer(objects_result)
            scene_context = self._extract_answer(context_result)

            objects = [o.strip() for o in raw_objects.split(",") if o.strip()] if isinstance(raw_objects, str) else []

            # --- Save results to state ---
            confidence = 0.9 if caption and objects else 0.6

            # Initialize AnalysisData if not exists
            if not state.data:
                state.data = AnalysisData()

            # Set image analysis directly in AnalysisData
            state.data.image_analysis = ImageAnalysisResult(
                description=caption,
                detected_objects=objects,
                scene_context=scene_context,
                confidence=confidence
            )

            logger.info(f"Image Analysis: {state.data.image_analysis.model_dump_json(indent=2)}")

        except Exception as e:
            logger.error(f"ImageAnalyzer failed: {e}")
            state.mark_error(HopStage.IMAGE_ANALYSIS, e)            

        return state
        
        
    # ----------------------------------------------------------
    # Helper to safely extract Moondream API output
    # ----------------------------------------------------------
    def _extract_answer(self, result) -> str:
        """Extracts the 'answer' field or builds a string if needed."""
        try:
            if isinstance(result, dict):
                return result.get("answer", "")
            elif hasattr(result, "__iter__"):
                return "".join(list(result))
            return str(result)
        except Exception:
            return str(result)