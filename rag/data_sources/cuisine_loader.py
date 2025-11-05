from datasets import load_dataset
import os, json

from utils.logger import get_logger

logger = get_logger(__name__)

def load_cuisine_data(target_dir: str, filename: str, sample_size: int | None = None):
    # type: ignore
    """
    Downloads and saves the worldcuisines/food-kb dataset.
    Optionally limits to a smaller sample for development.

    Args:
        target_dir: Directory where the dataset will be saved.
        sample_size: Optional limit on the number of records to save.
    """
    os.makedirs(target_dir, exist_ok=True)
    logger.info("Loading worldcuisines/food-kb dataset...")

    dataset = load_dataset("worldcuisines/food-kb", split="main")
    total_records = len(dataset) # type: ignore
    logger.info(f"Total records in dataset: {total_records:,}")

    if sample_size:
        dataset = dataset.select(range(min(sample_size, total_records))) # type: ignore
        logger.info(f"Using sample subset of {len(dataset):,} records")

    out_path = os.path.join(target_dir, filename)
    with open(out_path, "w", encoding="utf-8") as f:
        for record in dataset:
            clean_record = {
                "name": record.get("name"), # type: ignore
                "cuisines": record.get("cuisines"), # type: ignore
                "area": record.get("area"), # type: ignore
                "countries": record.get("countries"), # type: ignore
                "text_description": record.get("text_description"), # type: ignore
                "image_url": record.get("image1_url"), # type: ignore
            }
            json.dump(clean_record, f, ensure_ascii=False)
            f.write("\n")

    file_size = os.path.getsize(out_path) / (1024**2)
    logger.info(f"Saved {len(dataset):,} records → {out_path} ({file_size:.2f} MB)") # type: ignore

    return out_path
