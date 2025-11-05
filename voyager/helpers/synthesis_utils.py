"""Utility helpers for synthesis workflow."""

from voyager.state.analysis_models import ImageAnalysisResult, SynthesisAnalysis
from voyager.helpers.llm_parser import parse_llm_output


def run_synthesis(llm, prompt: str, image_analysis: ImageAnalysisResult) -> SynthesisAnalysis:
    """Unified helper to run synthesis LLM and parse results."""
    response = llm.invoke(prompt)
    llm_output = getattr(response, "content", str(response))
    return parse_llm_output(llm_output, image_analysis)

