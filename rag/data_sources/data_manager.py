import os
import concurrent.futures

from rag.data_sources.kaggle_loader import load_kaggle_recipes
from rag.data_sources.usda_loader import load_usda_foundation
from rag.data_sources.cuisine_loader import load_cuisine_data
from utils.hugging_face_login import hf_login
from rag.data_sources.data_paths import DATASET_CONFIGS
from utils.logger import get_logger

logger = get_logger(__name__)
hf_login()


def is_file_valid(path: str) -> bool:
    """Return True only if the file or folder exists and is non-empty."""
    if not os.path.exists(path):
        return False

    if os.path.isfile(path):
        return os.path.getsize(path) > 1024  # non-empty file
    elif os.path.isdir(path):
        # Check if folder contains any files
        for _, _, files in os.walk(path):
            if files:  # folder has files
                return True
        return False  # empty folder
    return False



def prepare_all_datasets():
    """
    Downloads and prepares all Food-Voyager datasets in parallel:
    - Kaggle (recipes + ingredients)
    - USDA FoundationFoods (nutrition)
    - worldcuisines/food-kb (cuisine)
    Only runs tasks for missing or empty files/folders.
    """
    logger.info("Starting unified dataset preparation (parallel mode)...")

    # Define mapping of dataset names to loader functions
    loaders = {
        "Kaggle Recipes": load_kaggle_recipes,
        "USDA Nutrition": load_usda_foundation,
        "World Cuisines": load_cuisine_data,
    }

    # Determine which datasets need downloading
    pending_tasks = {}
    for name, func in loaders.items():
        folder = DATASET_CONFIGS[name]["folder"]
        filename = DATASET_CONFIGS[name]["filename"]
        full_path = os.path.join(folder, filename)

        if not is_file_valid(full_path):
            pending_tasks[name] = (func, folder, filename)
        else:
            logger.info(f"{name} already exists → {full_path}")

    if not pending_tasks:
        logger.info("All datasets already prepared — nothing to download.")
        return {k: "Already exists" for k in loaders}

    logger.info(f"Preparing {len(pending_tasks)} dataset(s): {', '.join(pending_tasks)}")

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        future_to_name = {
            executor.submit(func, folder, filename): name
            for name, (func, folder, filename) in pending_tasks.items()
        }

        for future in concurrent.futures.as_completed(future_to_name):
            name = future_to_name[future]
            try:
                path = future.result()
                results[name] = path
                logger.info(f"{name} dataset ready → {path}")
            except Exception as e:
                results[name] = f"Failed: {e}"
                logger.error(f"{name} dataset failed → {e}")

    logger.info("\nDataset preparation summary:")
    for k, v in results.items():
        logger.info(f"  - {k}: {v}")

    logger.info("\nAll parallel dataset downloads complete.")
    return results
