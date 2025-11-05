from typing import Any, Dict, List
from utils.logger import get_logger
from utils.chroma_collections import get_collection_names
from rag.embeddings.chroma_client import get_client

logger = get_logger(__name__)

def query_collections(query_text: str, top_k: int = 4):
    """
    Query all configured Chroma collections and merge the top results.
    Automatically initializes a Chroma client internally.
    """
    logger.info("Initializing Chroma client for vector search...")
    client = get_client()
    collections = get_collection_names()

    results = []
    existing_collections = {c.name: c for c in client.list_collections()}
    for coll_name in collections:
        try:
            collection = existing_collections.get(coll_name)
            if not collection:
                logger.warning(f"Collection '{coll_name}' does not exist. Skipping.")
                continue

            response = collection.query(query_texts=[query_text], n_results=top_k)

            docs = response.get("documents")
            metas = response.get("metadatas")

            if not docs or not metas or not docs[0]:
                logger.info(f"No results found in collection: {coll_name}")
                continue

            for doc, meta in zip(docs[0], metas[0]):
                if doc is None:
                    continue
                results.append({
                    "text": doc,
                    "metadata": {**(meta or {}), "source": coll_name}
                })  

            logger.info(f"Queried {coll_name}: {len(docs[0])} results")
        except Exception as e:
            logger.error(f"Failed to query {coll_name}: {e}")
            continue

    logger.info(f"Total retrieved documents: {len(results)}")
    return results