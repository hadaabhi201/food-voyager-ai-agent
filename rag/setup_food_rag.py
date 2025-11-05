# voyager/rag/setup_food_rag.py
import time
from utils.logger import get_logger
from rag.data_sources.data_manager import prepare_all_datasets
from rag.embeddings.embedding_manager import run_embedding_pipeline
from rag.embeddings.chroma_setup import init_chroma_collections

logger = get_logger(__name__)


def setup_food_rag():
    start_time = time.time()
    logger.info("Starting Food-Voyager RAG setup...")

    # Step 1: Prepare datasets
    logger.info("Checking and downloading datasets if missing...")
    dataset_results = prepare_all_datasets()
    for k, v in dataset_results.items():
        logger.info(f"  {k}: {v}")
    logger.info("Dataset preparation complete.\n")

    # Step 2: Initialize Chroma collections
    init_chroma_collections()

    # Step 3: Run embedding ingestion pipeline
    results = run_embedding_pipeline()

    # Step 4: Summary
    elapsed = time.time() - start_time
    logger.info("\n===== Food-Voyager RAG Setup Summary =====")
    for name, status in results.items():
        logger.info(f"  {name}: {status}")
    logger.info(f"Total runtime: {elapsed:.2f} sec")
    logger.info("Food-Voyager RAG setup complete.\n")


if __name__ == "__main__":
    setup_food_rag()
