import json
import hashlib
from typing import Any, Dict, Optional


def load_jsonl(path: str):
    """
    Loads a .jsonl dataset where each line is a JSON object.
    Returns a generator (lazy loading for huge file sizes).
    """
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def normalize_text(text: str) -> str:
    """
    Clean up text for embedding input.
    - Lowercase
    - Strip whitespace
    """
    if not isinstance(text, str):
        return ""
    return text.replace("\n", " ").strip().lower()


def build_product_text(record: Dict[str, Any]) -> str:
    """
    Convert a product record into a single combined text for embeddings.
    You can tune this depending on dataset characteristics.

    Example dataset structure:
    {
        "main_category": "AMAZON FASHION",
        "title": "...",
        "description": [],
        "features": [],
        ...
    }
    """
    title = record.get("title", "")
    desc = " ".join(record.get("description", []))
    features = " ".join(record.get("features", []))
    category = record.get("main_category", "")

    combined = f"{title}. {desc}. {features}. Category: {category}"

    return normalize_text(combined)


def md5_hash(text: str) -> str:
    """
    Create a hash key for caching.
    """
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def to_json(obj: Any, pretty: bool = False) -> str:
    """
    Convert Python to JSON safely.
    """
    if pretty:
        return json.dumps(obj, indent=2, ensure_ascii=False)
    return json.dumps(obj, ensure_ascii=False)


def safe_get_image(record: Dict[str, Any]) -> Optional[str]:
    """
    Get a single main image URL (hi_res preferred).
    """
    images = record.get("images", [])
    if not images:
        return None

    # Prefer hi_res first
    for img in images:
        if "hi_res" in img:
            return img["hi_res"]

    # Fallback to large
    return images[0].get("large")


def format_product_output(record: Dict[str, Any], score: float):
    """
    Format final API output for a product.
    """
    return {
        "asin": record.get("parent_asin"),
        "title": record.get("title"),
        "category": record.get("main_category"),
        "rating": record.get("average_rating"),
        "price": record.get("price"),
        "image": safe_get_image(record),
        "vector_score": score,
    }
