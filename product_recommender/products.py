"""Load products from the JSON file and turn each one into a single text for embedding."""
import html
import json
import re

from config import CURRENCY, DATA_FILE

_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


def clean_html(raw: str | None) -> str:
    """Remove HTML tags/entities and collapse whitespace."""
    if not raw:
        return ""
    text = _TAG_RE.sub(" ", raw)
    text = html.unescape(text)
    return _SPACE_RE.sub(" ", text).strip()


def fmt_price(value) -> str:
    """850.0 -> '850', 99.5 -> '99.5'."""
    if value is None:
        return ""
    return f"{value:g}" if isinstance(value, float) else str(value)


def load_products(path=DATA_FILE) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    return payload["data"]


def build_text(p: dict) -> str:
    """
    The text that gets embedded: name, brand, category, sub category,
    sub-sub categories, price and description. Empty fields are skipped.
    """
    subsubs = ", ".join(s["name"] for s in p.get("subsubcategories") or [] if s.get("name"))
    parts = [
        ("Name", p.get("name")),
        ("Brand", p.get("brand")),
        ("Category", p.get("category")),
        ("Subcategory", p.get("subcategory")),
        ("Type", subsubs),
        ("Price", f"{fmt_price(p.get('price_after'))} {CURRENCY}" if p.get("price_after") is not None else ""),
        ("Description", clean_html(p.get("short_description"))),
    ]
    return "\n".join(f"{label}: {value}" for label, value in parts if value)


def build_metadata(p: dict) -> dict:
    """Metadata stored next to the vector (Chroma does not accept None values)."""
    images = p.get("images") or []
    subsubs = ", ".join(s["name"] for s in p.get("subsubcategories") or [] if s.get("name"))
    return {
        "product_id": int(p["id"]),
        "name": p.get("name") or "",
        "brand": p.get("brand") or "",
        "category": p.get("category") or "",
        "subcategory": p.get("subcategory") or "",
        "subsubcategories": subsubs,
        "price": float(p.get("price_after") or 0),
        "price_before": float(p.get("price_before") or 0),
        "image": images[0] if images else "",
    }
