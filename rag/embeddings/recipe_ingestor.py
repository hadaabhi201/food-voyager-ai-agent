from rag.embeddings.chroma_client import get_client
from rag.embeddings.ingestion_utils import ingest_documents
from rag.processors.recipe_processor import process_recipes
from utils.logger import get_logger

logger = get_logger(__name__)

def ingest_kaggle_data(file_path: str):
    """
    Ingests Kaggle recipe dataset into 'food_recipes' and 'food_ingredients' collections.
    """
    client = get_client()
    docs = process_recipes(file_path)

    if not docs:
        logger.warning(f"No documents found at path: {file_path}. Skipping ingestion.")
        return {"recipes": 0, "ingredients": 0}

    # Split into two logical views: recipes vs ingredients
    recipe_docs = docs
    ingredient_docs = [
        {
            "id": d["id"].replace("recipe_", "ing_"),
            "text": d["metadata"]["title"] + " ingredients: " + d["text"].split("Ingredients:")[-1],
            "metadata": {"source": "kaggle_food_recipes", "type": "ingredient"}
        }
        for d in docs if "Ingredients:" in d["text"]
    ]

    total_r = ingest_documents(client, "food_recipes", recipe_docs)
    total_i = ingest_documents(client, "food_ingredients", ingredient_docs)

    logger.info(f"Ingested {total_r:,} recipes and {total_i:,} ingredients into Chroma.")
