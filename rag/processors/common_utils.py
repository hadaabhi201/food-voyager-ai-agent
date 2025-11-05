import re
import uuid
from typing import Any

def clean_text(text: str | None) -> str:
    """
    Normalize whitespace, remove line breaks, and lowercase for consistency.
    """
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text

def safe_get(record: dict[str, Any], key: str) -> str:
    """
    Safe getter that returns cleaned string or empty string.
    """
    value = record.get(key, "")
    if isinstance(value, (list, dict)):
        value = str(value)
    return clean_text(str(value))

def make_id(prefix: str) -> str:
    """
    Generate a short unique identifier.
    """
    return f"{prefix}_{uuid.uuid4().hex[:8]}"

def sanitize_text_for_id(text: str) -> str:
    """
    Convert text into a lowercase, underscore-separated, alphanumeric ID-friendly string.
    Removes punctuation, special characters, and extra underscores.
    Example:
        "Apple, raw" -> "apple_raw"
        "Chicken (grilled)" -> "chicken_grilled"
    """
    if not text:
        return ""
    safe = re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_")
    return safe
