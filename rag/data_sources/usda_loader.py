import os
import requests
import zipfile
from io import BytesIO
from utils.logger import get_logger

logger = get_logger(__name__)

def load_usda_foundation(target_dir: str, filename: str):
    """
    Downloads and extracts the USDA FoundationFoods dataset JSON file.

    Args:
        target_dir: Directory where the dataset will be stored.
        filename: Desired final filename (e.g., "usda_foundation.json")
    """
    os.makedirs(target_dir, exist_ok=True)

    # USDA ZIP filename (fixed URL)
    zip_name = "FoodData_Central_foundation_food_json_2025-04-24.zip"
    url = f"https://fdc.nal.usda.gov/fdc-datasets/{zip_name}"

    logger.info(f"Downloading USDA FoundationFoods dataset from {url}...")

    # Download dataset
    r = requests.get(url, allow_redirects=True, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Failed to fetch USDA dataset: HTTP {r.status_code}")

    # Extract and find the JSON file
    with zipfile.ZipFile(BytesIO(r.content)) as z:
        # Look for foundation foods JSON file
        json_files = [name for name in z.namelist() if name.endswith('.json') and 'foundation' in name.lower()]
        
        if not json_files:
            # Fallback to any JSON file
            json_files = [name for name in z.namelist() if name.endswith('.json')]
        
        if not json_files:
            raise FileNotFoundError("No JSON file found in USDA dataset")
        
        # Use the first found JSON file
        json_file_name = json_files[0]
        
        # Extract just the JSON file
        with z.open(json_file_name) as json_file:
            json_content = json_file.read()
        
        logger.info(f"Found and extracted: {json_file_name}")

    # Write to final destination
    final_path = os.path.join(target_dir, filename)
    with open(final_path, 'wb') as f:
        f.write(json_content)

    logger.info(f"USDA FoundationFoods dataset ready → {final_path}")
    return final_path