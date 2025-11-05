from datasets import load_dataset
import json, os

from utils.logger import get_logger

logger = get_logger(__name__)

def load_kaggle_recipes(target_dir: str, filename: str):
    os.makedirs(target_dir, exist_ok=True)
    logger.info("Downloading Hieu-Pham/kaggle_food_recipes dataset...")

    dataset = load_dataset("Hieu-Pham/kaggle_food_recipes", split="train")
    data = [dict(row) for row in dataset] # type: ignore

    out_path = os.path.join(target_dir, filename)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    logger.info(f"{len(data)} recipes to {out_path}")

    return out_path