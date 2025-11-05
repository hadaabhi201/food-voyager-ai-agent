

"""Helper module for structured LLM prompt generation."""
from voyager.state.analysis_models import ImageAnalysisResult


def build_image_only_prompt(image_analysis: ImageAnalysisResult) -> str:
    """Prompt for image-only visual reasoning."""
    return f"""
    You are a visual analysis expert. Provide a detailed interpretation of this image.

    IMAGE DATA:
    Description: {image_analysis.description}
    Detected Objects: {', '.join(image_analysis.detected_objects)}
    Scene Context: {image_analysis.scene_context or 'Not specified'}
    Confidence: {image_analysis.confidence}

    Please describe:
    1. The image in rich detail
    2. How the objects interact
    3. The overall scene, mood, or setting
    4. Any cultural or contextual insight

    Format as:
    FINAL_ANSWER: ...
    SYNTHESIZED_CONTEXT: ...
    CONFIDENCE: 0.0–1.0
    """.strip()


def build_reasoning_prompt(question: str, plan, image_analysis: ImageAnalysisResult) -> str:
    """Prompt for reasoning-based synthesis (image + question)."""
    return f"""
    You are a multimodal reasoning expert.
    Use the reasoning plan and image context below to answer clearly and concisely.

    Question: {question or "No question provided."}
    Reasoning Plan Summary: {plan.plan_summary}
    Steps: {', '.join(plan.plan_steps)}

    Visual Context:
    Description: {image_analysis.description}
    Detected Objects: {', '.join(image_analysis.detected_objects)}
    Scene Context: {image_analysis.scene_context}

    Provide:
    FINAL_ANSWER: ...
    SYNTHESIZED_CONTEXT: ...
    CONFIDENCE: 0.0–1.0
    """.strip()




