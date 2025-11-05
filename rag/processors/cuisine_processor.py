import json
from rag.processors.common_utils import clean_text, make_id
from utils.logger import get_logger

logger = get_logger(__name__)

def process_cuisines(file_path: str):
    """
    Process world cuisines dataset into descriptive text.
    Each entry summarizes the dish, its region, and cuisine type.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f.readlines() if line.strip()]

    documents = []
    for row in data:
        name = clean_text(row.get("name"))
        cuisines = clean_text(", ".join(row.get("cuisines", []) if isinstance(row.get("cuisines"), list) else [str(row.get("cuisines"))]))
        area = clean_text(", ".join(row.get("area", []) if isinstance(row.get("area"), list) else [str(row.get("area"))]))
        countries = clean_text(", ".join(row.get("countries", []) if isinstance(row.get("countries"), list) else [str(row.get("countries"))]))
        desc = clean_text(row.get("text_description"))

        text = clean_text(f"{name} is a {cuisines} dish from {area} ({countries}). {desc}")
        metadata = {
            "source": "world_cuisines",
            "name": name,
            "region": area,
            "countries": countries
        }

        documents.append({
            "id": make_id("cuisine"),
            "text": text,
            "metadata": metadata
        })

    logger.info(f"Processed {len(documents):,} cuisine records from {file_path}")
    return documents
