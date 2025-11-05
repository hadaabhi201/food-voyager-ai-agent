import re
from rag.processors.common_utils import clean_text, safe_get, make_id, sanitize_text_for_id


# -------------------------------------------------------------------
# clean_text tests
# -------------------------------------------------------------------
def test_clean_text_normalizes_whitespace():
    """clean_text should replace multiple spaces/newlines with single space."""
    text = " This   is\n a\t test   "
    result = clean_text(text)
    assert result == "This is a test"


def test_clean_text_handles_empty_and_none():
    """clean_text should return empty string for None or empty input."""
    assert clean_text("") == ""
    assert clean_text(None) == ""


def test_clean_text_preserves_case_and_trims():
    """clean_text should trim edges but not alter words otherwise."""
    assert clean_text("  Hello World!  ") == "Hello World!"


# -------------------------------------------------------------------
# safe_get tests
# -------------------------------------------------------------------
def test_safe_get_with_normal_string():
    record = {"Title": "  Pasta Recipe "}
    assert safe_get(record, "Title") == "Pasta Recipe"


def test_safe_get_with_missing_key():
    """safe_get should return empty string for missing keys."""
    record = {"Title": "Pasta"}
    assert safe_get(record, "Ingredients") == ""


def test_safe_get_with_list_or_dict_values():
    """safe_get should convert list/dict to string and clean whitespace."""
    record = {
        "Ingredients": ["Tomato ", " Basil"],
        "Meta": {"difficulty": "Easy", "prep": " 10min "}
    }
    assert isinstance(safe_get(record, "Ingredients"), str)
    assert "Tomato" in safe_get(record, "Ingredients")
    assert "Basil" in safe_get(record, "Ingredients")
    assert isinstance(safe_get(record, "Meta"), str)
    assert "difficulty" in safe_get(record, "Meta")


def test_safe_get_with_nested_whitespace():
    """safe_get should clean extra whitespace within value."""
    record = {"Info": "  Line1 \n Line2  "}
    assert safe_get(record, "Info") == "Line1 Line2"


# -------------------------------------------------------------------
# make_id tests
# -------------------------------------------------------------------
def test_make_id_generates_unique_short_ids():
    """make_id should create unique ids with correct prefix and format."""
    prefix = "recipe"
    id1 = make_id(prefix)
    id2 = make_id(prefix)

    assert id1.startswith("recipe_")
    assert id2.startswith("recipe_")
    assert id1 != id2
    assert re.match(r"^recipe_[a-f0-9]{8}$", id1)


def test_make_id_prefix_customization():
    """make_id should respect different prefixes."""
    assert make_id("item").startswith("item_")
    assert make_id("food").startswith("food_")

def test_sanitize_text_for_id_removes_punctuation():
    """Should replace punctuation with underscores and lowercase text."""
    assert sanitize_text_for_id("Apple, raw") == "apple_raw"
    assert sanitize_text_for_id("Chicken (grilled)") == "chicken_grilled"
    assert sanitize_text_for_id("Cabbage - raw!") == "cabbage_raw"


def test_sanitize_text_for_id_removes_multiple_specials():
    """Should compress multiple special characters into single underscores."""
    assert sanitize_text_for_id("Fish--Steamed  &  Lemon!") == "fish_steamed_lemon"


def test_sanitize_text_for_id_trims_underscores():
    """Should not have leading or trailing underscores."""
    assert sanitize_text_for_id("  Rice Bowl  ") == "rice_bowl"
    assert sanitize_text_for_id("!!!Soup!!!") == "soup"


def test_sanitize_text_for_id_empty_or_none():
    """Should handle empty and None inputs safely."""
    assert sanitize_text_for_id("") == ""
