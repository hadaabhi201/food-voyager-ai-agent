import os
import chromadb
from chromadb.utils import embedding_functions
from utils.logger import get_logger

logger = get_logger(__name__)

CHROMA_PATH = "rag/chroma_db"
_client_instance = None
# Use a lightweight built-in embedding function

embedding_fn = embedding_functions.DefaultEmbeddingFunction()

def get_client():
    """
    Returns a singleton PersistentClient instance for ChromaDB.
    Uses built-in embeddings for local inference (no API keys).
    """
    global _client_instance
    if _client_instance is None:
        os.makedirs(CHROMA_PATH, exist_ok=True)
        _client_instance = chromadb.PersistentClient(path=CHROMA_PATH)
        logger.info(f"Initialized Chroma client at: {CHROMA_PATH}")
    return _client_instance


def get_collection(client, name: str):
    """
    Retrieve or create a collection with a built-in embedding function.
    """
    return client.get_or_create_collection(
        name=name,
        embedding_function=embedding_fn
    )
