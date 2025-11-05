from voyager.helpers.prompt_builder import build_image_only_prompt, build_reasoning_prompt
from voyager.helpers.synthesis_utils import run_synthesis
from voyager.state.analysis_models import AnalysisData, SynthesisAnalysis
from voyager.state.enums import ProcessingPath, HopStage
from voyager.state.voyager_state import VoyagerState
from utils.llm_registry import llm_registry
from utils.logger import get_logger

logger = get_logger(__name__)

class Synthesizer:    
    def __init__(self):
        self.llm = llm_registry.get_reasoning_llm()
        logger.info("SynthesizerNode initialized")

    def synthesize(self, state: VoyagerState) -> VoyagerState:
        # Initialize AnalysisData if not exists
        if not state.data:
            state.data = AnalysisData()
        synthesis = None
        
        try:
            state.record_hop(HopStage.SYNTHESIS)
            logger.info(f"Synthesizer Analysis: started")

            path = state.processing_path
            image_analysis = state.data.image_analysis
            plan = state.data.reasoning_plan

            if not image_analysis:
                logger.warning("No image data found — skipping synthesis")
                return state
            
            # Handle missing reasoning plan for IMAGE_QUESTION path
            if path == ProcessingPath.IMAGE_QUESTION and not plan:
                logger.warning("No reasoning plan found for IMAGE_QUESTION path, using fallback")
                return self._fallback_synthesis(state)

            if path == ProcessingPath.IMAGE_ONLY:
                prompt = build_image_only_prompt(image_analysis)
            else:
                prompt = build_reasoning_prompt(
                    state.input_data.get("question", ""), plan, image_analysis
                )
            
            logger.info("Invoking synthesis LLM...")
            synthesis = run_synthesis(self.llm, prompt, image_analysis)
            
            if synthesis and synthesis.final_answer:
                state.data.synthesis_analysis = synthesis
                logger.info(f"Synthesizer completed: {synthesis.final_answer[:100]}...")

            else:
               self._fallback_synthesis(state)
            
        except Exception as e:
            logger.error(f"Synthesizer failed: {e}")
            state.mark_error(HopStage.SYNTHESIS, e)
        
        return state
    
    def _fallback_synthesis(self, state: VoyagerState) -> VoyagerState:
        """Fallback when no plan is available."""
        if state.data is None:
            state.data = AnalysisData()

        state.data.synthesis_analysis =SynthesisAnalysis(
            synthesized_context=f"Could not find the proper plan to execute",
            final_answer="I'm having trouble processing your question. Could you try rephrasing it?",
            confidence=0.1,
        )
        
        return state
