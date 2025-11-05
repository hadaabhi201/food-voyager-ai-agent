import json
from utils.logger import get_logger
from rag.processors.common_utils import sanitize_text_for_id

logger = get_logger(__name__)

def process_nutrition(path: str) -> list[dict]:
    """
    Parse all USDA FoundationFoods records and prepare them for Chroma ingestion.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)  

    if "FoundationFoods" not in data or not isinstance(data["FoundationFoods"], list):
        logger.error("Invalid USDA FoundationFoods format.")
        return []

    records = []
    total = len(data["FoundationFoods"])
    logger.info(f"Processing {total:,} USDA nutrition records...")

    for idx, row in enumerate(data["FoundationFoods"], start=1):
        try:
            desc = row.get("description", "Unknown food")
            nutrients = row.get("foodNutrients", [])

            nutrient_names = []
            for n in nutrients:
                nutrient = n.get("nutrient", {})
                name = nutrient.get("name")
                if name:
                    nutrient_names.append(name)

            text = f"{desc}. Contains nutrients: {', '.join(nutrient_names)}"
            record = {
                "id": f"{idx}_{sanitize_text_for_id(desc)}",
                "text": text,
                "metadata": {
                    "source": "usda_foundation",
                    "data_type": "nutrition",
                    "food_class": row.get("foodClass"),
                    "nutrient_count": len(nutrients),
                },
            }
            records.append(record)

            if idx % 500 == 0:
                logger.info(f"Processed {idx:,}/{total:,} records...")

        except Exception as e:
            logger.error(f"Failed to parse record #{idx}: {e}")
            continue

    logger.info(f"Successfully processed {len(records):,} USDA nutrition records.")
    return records
