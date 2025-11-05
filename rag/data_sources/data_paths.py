from enum import Enum
import os

BASE_DIR = "rag/tmp/food_data"

class DataPaths(str, Enum):
    KAGGLE_RECIPES = os.path.join(BASE_DIR, "kaggle_food_recipes.json")
    USDA_FOUNDATION = os.path.join(BASE_DIR, "usda_foundation.json")
    CUISINES = os.path.join(BASE_DIR, "food_cuisines_train.json")

# Optional central mapping for cleaner management
DATASET_CONFIGS = {
    "Kaggle Recipes": {
        "folder": BASE_DIR,
        "filename": os.path.basename(DataPaths.KAGGLE_RECIPES),
    },
    "USDA Nutrition": {
        "folder": BASE_DIR,
        "filename": os.path.basename(DataPaths.USDA_FOUNDATION),
    },
    "World Cuisines": {
        "folder": BASE_DIR,
        "filename": os.path.basename(DataPaths.CUISINES),
    },
}
