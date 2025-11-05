from rag.embeddings.chroma_client import get_client
from rag.embeddings.ingestion_utils import ingest_documents
from rag.processors.nutrition_processor import process_nutrition
from utils.logger import get_logger

logger = get_logger(__name__)

def ingest_usda_data(file_path: str):
    """
    Ingests USDA nutrition dataset into 'food_nutrition' collection.
    """
    client = get_client()
    docs = process_nutrition(file_path)
    total = ingest_documents(client, "food_nutrition", docs)
    logger.info(f"Ingested {total:,} nutrition records into Chroma.")
