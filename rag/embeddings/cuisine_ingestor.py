from rag.embeddings.chroma_client import get_client
from rag.embeddings.ingestion_utils import ingest_documents
from rag.processors.cuisine_processor import process_cuisines
from utils.logger import get_logger

logger = get_logger(__name__)

def ingest_cuisine_data(file_path: str):
    """
    Ingests world cuisines dataset into 'food_cuisines' collection.
    """
    client = get_client()
    docs = process_cuisines(file_path)
    total = ingest_documents(client, "food_cuisines", docs)
    logger.info(f"Ingested {total:,} cuisine records into Chroma.")
