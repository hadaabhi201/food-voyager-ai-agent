from enum import Enum


class ProcessingPath(str, Enum):
    IMAGE_ONLY = "image_only"
    IMAGE_QUESTION = "image_question"
    QUESTION_ONLY = "question_only"
    FOLLOW_UP_QUESTION = "follow_up_question"


class ErrorType(str, Enum):
    VALIDATION_ERROR = "validation_error"
    PROCESSING_ERROR = "processing_error"
    EXTERNAL_SERVICE_ERROR = "external_service_error"
    UNKNOWN_ERROR = "unknown_error"


class QuestionType(Enum):
        # Existing question types
    BASIC_IDENTIFICATION = "basic_identification"
    OBJECT_FOCUSED = "object_focused"    
    
    # New food-related question types
    FOOD_IDENTIFICATION = "food_identification"
    RECIPE_QUESTION = "recipe_question"
    INGREDIENT_ANALYSIS = "ingredient_analysis"
    NUTRITION_QUERY = "nutrition_query"
    CUISINE_CONTEXT = "cuisine_context"

class HopStage(Enum):
    """Execution stages (hops) of the Voyager-MM reasoning graph."""
    IMAGE_ANALYSIS = 1
    PLANNING = 2
    RETRIEVAL = 3
    SYNTHESIS = 4
    WEB_SEARCH = 5
    FORMAT = 6

