"""
Reasoning templates define structured step-by-step plans for each high-level question category.
They are retrieved by the PlannerNode after classification.
"""



from voyager.state.enums import QuestionType


REASONING_TEMPLATES = {
    QuestionType.BASIC_IDENTIFICATION.value: {
        "plan_summary": (
            "Identify all visible entities in the image and describe the scene composition "
            "in clear, human-readable language."
        ),
        "plan_steps": [
            "detect_objects",
            "group_objects_by_category", 
            "summarize_overall_scene",
        ],
        "needs_retrieval": False,
    },

    QuestionType.OBJECT_FOCUSED.value: {
        "plan_summary": (
            "Focus on a specific object or group of objects mentioned in the question. "
            "Determine presence, count, or key attributes as needed."
        ),
        "plan_steps": [
            "detect_objects",
            "match_target_entities",
            "extract_visual_attributes", 
            "generate_quantitative_or_descriptive_answer",
        ],
        "needs_retrieval": False,
    },

    # FOOD TEMPLATES
    QuestionType.FOOD_IDENTIFICATION.value: {
        "plan_summary": "Identify food type, cuisine origin, and retrieve basic food information",
        "plan_steps": ["detect_food_objects", "match_food_patterns", "retrieve_food_context"],
        "needs_retrieval": True,
    },
    QuestionType.RECIPE_QUESTION.value: {
        "plan_summary": "Find recipe instructions, cooking methods, and preparation steps",
        "plan_steps": ["extract_recipe_query", "retrieve_cooking_instructions", "synthesize_cooking_steps"],
        "needs_retrieval": True,
    },
    QuestionType.INGREDIENT_ANALYSIS.value: {
        "plan_summary": "Analyze ingredients, composition, and potential allergens",
        "plan_steps": ["identify_ingredients", "retrieve_ingredient_info", "analyze_composition"],
        "needs_retrieval": True,
    },
    QuestionType.NUTRITION_QUERY.value: {
        "plan_summary": "Provide nutritional information, calorie estimates, and health context",
        "plan_steps": ["identify_food_type", "retrieve_nutrition_data", "analyze_health_context"],
        "needs_retrieval": True,
    },
    QuestionType.CUISINE_CONTEXT.value: {
        "plan_summary": "Provide cultural context, cuisine origin, and traditional significance",
        "plan_steps": ["identify_cuisine_patterns", "retrieve_cultural_context", "synthesize_cultural_significance"],
        "needs_retrieval": True,
    },
}

    