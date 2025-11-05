import json
from rag.processors.common_utils import clean_text, make_id, safe_get
from utils.logger import get_logger

logger = get_logger(__name__)

def process_recipes(file_path: str) -> list:
    """
    Convert Kaggle recipe dataset into standardized text + metadata objects.
    Each record combines the recipe name, ingredients, and instructions.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = []
    for row in data:
        title = safe_get(row, "Title")
        ingredients = safe_get(row, "Ingredients") or safe_get(row, "Cleaned_Ingredients")
        instructions = safe_get(row, "Instructions")

        text = clean_text(f"{title}. Ingredients: {ingredients}. Instructions: {instructions}")
        metadata = {
            "source": "kaggle_food_recipes",
            "title": title,
            "image": row.get("Image_Name", None)
        }

        documents.append({
            "id": make_id("recipe"),
            "text": text,
            "metadata": metadata
        })
    logger.info(f"Processed {len(documents):,} recipe records from {file_path}")
    return documents
