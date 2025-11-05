from typing import Optional


class ClassificationPrompts:
    """Prompt templates for question classification."""
    
    SYSTEM_PROMPT = """You are a question classification expert. Your task is to analyze questions about images and classify them into one of four types:

1. BASIC_IDENTIFICATION: Questions asking "what do you see?", "what is this?", general description of image content
2. OBJECT_FOCUSED: Questions about specific objects - presence ("is there a car?"), counting ("how many people?"), attributes ("what color is the car?")
3. SPATIAL_LOCATION: Questions about object positions - "where is the cat?", "next to the table", spatial relationships
4. CONTEXT_ACTIVITY: Questions about scene context, activities, reasons, locations, timing - "what are they doing?", "where is this?", "why are they running?"

Respond with ONLY the classification type (basic_identification, object_focused, spatial_location, or context_activity). No explanations."""

    def build_classification_prompt(self, question: str) -> str:
        """
        Build classification prompt with optional context.
        
        Args:
            question: The question to classify
            context: Optional context about the image
            
        Returns:
            Formatted prompt string
        """
        base_prompt = f"Question: {question}"    
                   
        base_prompt += "\n\nClassification:"
        
        return base_prompt

    PROMPT_WITH_EXAMPLES = """Classify this question about an image:

Question: {question}

Examples:
- "What do you see?" → basic_identification
- "Is there a car?" → object_focused  
- "How many people?" → object_focused
- "What color is the car?" → object_focused
- "Where is the cat?" → spatial_location
- "What are they doing?" → context_activity
- "Where was this photo taken?" → context_activity

Classification:"""