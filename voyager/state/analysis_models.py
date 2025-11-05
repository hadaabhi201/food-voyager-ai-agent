from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
    

class SupportingFact(BaseModel):
    """Represents a single retrieved supporting evidence or snippet."""
    source: str
    content: str
    relevance: Optional[float] = None

class QuestionAnswer(BaseModel):
    """Stores a single question-answer pair for multi-question reasoning."""
    question: str
    answer: str
    confidence: Optional[float] = None
    timestamp: Optional[str] = None


class ImageAnalysisResult(BaseModel):
    """Result of analyzing an image (caption, objects, etc.)."""
    description: str
    detected_objects: List[str] = Field(default_factory=list)
    food_type: Optional[str] = None
    scene_context: Optional[str] = None
    confidence: Optional[float] = None
    

class ReasoningPlan(BaseModel):
    """Result of Planning information to define reasoning plan."""
    question_type: str
    plan_summary: str
    plan_steps: List[str] = Field(default_factory=list)
    needs_retrieval: bool


class SynthesisAnalysis(BaseModel):
    """Result of synthesizing information from multiple sources."""
    synthesized_context: Optional[str] = None
    final_answer: Optional[str] = None
    confidence: Optional[float] = None

class RetrievalPassage(BaseModel):
    text: str
    metadata: Dict[str, Any]

class RetrievalResult(BaseModel):
    query: str
    results: List[RetrievalPassage] = Field(default_factory=list)
    top_k: int
    

class AnalysisData(BaseModel):
    """Aggregated reasoning data across all hops and follow-ups."""
    image_analysis: Optional[ImageAnalysisResult] = None
    reasoning_plan: Optional[ReasoningPlan] = None
    retrieval_result: Optional[RetrievalResult] = None
    synthesis_analysis: Optional[SynthesisAnalysis] = None    
    final_answer: Optional[str] = None
    confidence: Optional[float] = None

