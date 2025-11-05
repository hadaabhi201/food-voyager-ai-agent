import concurrent.futures
import time
from utils.logger import get_logger
from rag.data_sources.data_paths import DataPaths
from rag.embeddings.recipe_ingestor import ingest_kaggle_data
from rag.embeddings.nutrition_ingestor import ingest_usda_data
from rag.embeddings.cuisine_ingestor import ingest_cuisine_data
from rag.embeddings.chroma_client import get_client

logger = get_logger(__name__)


def run_embedding_pipeline():
    """
    Orchestrates all embedding ingestions into ChromaDB in parallel.
    Handles: Kaggle Recipes, USDA Nutrition, and World Cuisines datasets.
    """
    logger.info("Initializing Chroma embedding pipeline...")

    # Ensure collections exist
    client = get_client()
    collections = [
        "food_recipes",
        "food_ingredients",
        "food_nutrition",
        "food_cuisines",
    ]
    for name in collections:
        client.get_or_create_collection(name=name)
    logger.info(f"Verified Chroma collections: {', '.join(collections)}")

    # Define ingestion tasks
    ingestion_jobs = {
        "Kaggle Recipes": lambda: ingest_kaggle_data(DataPaths.KAGGLE_RECIPES.value),
        "USDA Nutrition": lambda: ingest_usda_data(DataPaths.USDA_FOUNDATION.value),
        "World Cuisines": lambda: ingest_cuisine_data(DataPaths.CUISINES.value),
    }

    results = {}
    logger.info("Starting parallel embedding ingestion...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        future_to_name = {}

        # Track start time per job
        for name, func in ingestion_jobs.items():
            start_time = time.perf_counter()
            future = executor.submit(_timed_job_wrapper, func,  start_time)
            future_to_name[future] = name

        for future in concurrent.futures.as_completed(future_to_name):
            name = future_to_name[future]
            try:
                future.result()
                results[name] = "Completed"
                logger.info(f"{name} ingestion finished successfully.")
            except Exception as e:
                results[name] = f"Failed: {e}"
                logger.error(f"{name} ingestion failed → {e}")

    logger.info("Embedding ingestion summary:")
    for name, status in results.items():
        logger.info(f"  {name}: {status}")

    logger.info("All embedding ingestion tasks completed.")
    return results

#  Helper wrapper for timing
def _timed_job_wrapper(func, start_time):
    """Runs an ingestion job and measures elapsed time."""
    try:
        func()
        elapsed = time.perf_counter() - start_time
        return True, elapsed
    except Exception as e:
        raise e
