"""Helper to parse structured text output from LLM responses."""
from voyager.state.analysis_models import SynthesisAnalysis, ImageAnalysisResult
from utils.logger import get_logger

logger = get_logger(__name__)


def parse_llm_output(llm_output: str, image_analysis: ImageAnalysisResult) -> SynthesisAnalysis:
    """Extracts structured sections from LLM output text."""
    final_answer, synthesized_context = "", ""
    confidence = image_analysis.confidence or 0.85
    try:
        lines = [l.strip() for l in llm_output.splitlines() if l.strip()]
        current_section = None

        for line in lines:
            if line.startswith("FINAL_ANSWER:"):
                current_section = "final"
                final_answer = line.replace("FINAL_ANSWER:", "").strip()
            elif line.startswith("SYNTHESIZED_CONTEXT:"):
                current_section = "context"
                synthesized_context = line.replace("SYNTHESIZED_CONTEXT:", "").strip()
            elif line.startswith("CONFIDENCE:"):
                current_section = None
                try:
                    confidence = float(line.replace("CONFIDENCE:", "").strip())
                except ValueError:
                    pass
            elif current_section == "final":
                final_answer += " " + line
            elif current_section == "context":
                synthesized_context += " " + line

        if not final_answer:
            final_answer = llm_output.strip()
            synthesized_context = "Generated descriptive synthesis from raw output."

    except Exception as e:
        logger.error(f"Error parsing LLM output: {e}")
        final_answer = llm_output.strip()
        confidence = (image_analysis.confidence or 1.0) * 0.8

    return SynthesisAnalysis(
        synthesized_context=synthesized_context,
        final_answer=final_answer,
        confidence=confidence,
    )
