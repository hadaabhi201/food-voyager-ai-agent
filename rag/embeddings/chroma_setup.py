import os
import json
from datetime import datetime
from chromadb import PersistentClient
from utils.logger import get_logger
from utils.chroma_collections import CHROMA_COLLECTIONS as collections

logger = get_logger(__name__)

# Define persistent storage path
CHROMA_PATH = "rag/chroma_db"

def init_chroma_collections():
    """
    Initialize and verify all required ChromaDB collections.
    Creates missing ones and generates a manifest file.
    """
    os.makedirs(CHROMA_PATH, exist_ok=True)
    logger.info(f"Initializing persistent Chroma client at {CHROMA_PATH}")

    client = PersistentClient(path=CHROMA_PATH)
    existing = {c.name for c in client.list_collections()}

    created, reused = [], []

    for name, desc in collections.items():
        if name not in existing:
            client.create_collection(name=name, metadata={"description": desc})
            created.append(name)
            logger.info(f"Created collection → {name}")
        else:
            reused.append(name)
            logger.info(f"Collection already exists → {name}")

    # Write manifest for auditability
    manifest = {
        "created_at": datetime.utcnow().isoformat(),
        "collections": {
            c: "created" if c in created else "existing"
            for c in collections
        },
    }

    manifest_path = os.path.join(CHROMA_PATH, "collections_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"Collections manifest written → {manifest_path}")
    logger.info(f"Chroma setup complete: {len(collections)} total collections")

    return manifest_path
