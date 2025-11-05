import time
from typing import Any

import concurrent.futures
from rag.embeddings.chroma_client import get_collection
from utils.logger import get_logger

logger = get_logger(__name__)

def ingest_documents(
    client,
    collection_name: str,
    documents: list[dict[str, Any]],
    batch_size: int = 100,
    max_workers: int = 2,
) -> int:
    """
    Ingests documents into ChromaDB in safe batches.
    Automatically handles large datasets efficiently.
    """
    if not documents:
        logger.warning(f"No documents for collection {collection_name}")
        return 0

    collection = get_collection(client, collection_name)
    total = len(documents)
    logger.info(f"Ingesting {total:,} documents into '{collection_name}' (batch_size={batch_size})")

    start_time = time.perf_counter()


    def process_batch(batch_id, batch):
        ids = [d["id"] for d in batch]
        texts = [d["text"] for d in batch]
        metadatas = [d["metadata"] for d in batch]
        collection.add(ids=ids, documents=texts, metadatas=metadatas)
        return len(batch)
    
    batches = [documents[i : i + batch_size] for i in range(0, total, batch_size)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_batch, i, batch): i for i, batch in enumerate(batches)}
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            i = futures[future]
            try:
                count = future.result()
                completed += count
                logger.info(f"Batch {i + 1}/{len(batches)} → Added {count:,} docs")
            except Exception as e:
                logger.error(f"Batch {i + 1} failed → {e}")

    elapsed = time.perf_counter() - start_time
    logger.info(f"Completed ingestion: {completed:,}/{total:,} docs → {collection_name} in {elapsed:.2f}s")
    return completed
