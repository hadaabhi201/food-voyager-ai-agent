"""
Central configuration for all ChromaDB collections used in Food-Voyager.
Accessible by both RAG ingestion and Voyager retrieval.
"""

CHROMA_COLLECTIONS = {
    "food_recipes": "Recipe instructions and cooking methods",
    "food_ingredients": "Ingredient information and relationships",
    "food_nutrition": "Nutritional facts and health information",
    "food_cuisines": "Cuisine types and cultural context",
}


def get_collection_names() -> list[str]:
    """Return list of all registered Chroma collection names."""
    return list(CHROMA_COLLECTIONS.keys())
