"""
Step 3: Streamlit interface.   Run with:  streamlit run app.py
Pick a product -> see the 10 most similar products with their similarity values.
"""
import html

import streamlit as st

from config import CURRENCY, TOP_K
from recommender import get_collection, list_products, recommend

st.set_page_config(page_title="Product Recommender", layout="wide")

st.markdown(
    """
    <style>
    .rtl {direction: rtl; text-align: right;}
    .pname {font-weight: 600; min-height: 3.2em; font-size: 0.95rem;}
    .muted {color: #888; font-size: 0.8rem;}
    .sim {font-weight: 700; font-size: 1.05rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_collection():
    return get_collection()


@st.cache_data
def load_catalog():
    return list_products(load_collection())


def product_card(p: dict, show_similarity: bool = False) -> None:
    if p["image"]:
        st.image(p["image"], use_container_width=True)
    st.markdown(f"<div class='pname rtl'>{html.escape(p['name'])}</div>", unsafe_allow_html=True)
    meta = " · ".join(x for x in [p["brand"], p["subcategory"]] if x)
    if meta:
        st.markdown(f"<div class='muted rtl'>{html.escape(meta)}</div>", unsafe_allow_html=True)
    st.markdown(f"**{p['price']:g} {CURRENCY}**")
    if show_similarity:
        st.markdown(
            f"<div class='sim'>Similarity: {p['similarity']:.4f} "
            f"<span class='muted'>({p['similarity'] * 100:.1f}%)</span></div>",
            unsafe_allow_html=True,
        )
        st.progress(max(0.0, min(1.0, p["similarity"])))


# ---------------------------------------------------------------- UI
st.title("Product Recommender")
st.caption("Embeddings: Ollama bge-m3 · Vector DB: ChromaDB · Metric: cosine similarity")

try:
    collection = load_collection()
    catalog = load_catalog()
except Exception:
    st.error("Index not found. Run `python build_index.py` first.")
    st.stop()

categories = ["All"] + sorted({p["category"] for p in catalog if p["category"]})
cat = st.sidebar.selectbox("Category filter", categories)
filtered = catalog if cat == "All" else [p for p in catalog if p["category"] == cat]

st.sidebar.write(f"{len(filtered)} products")
by_id = {p["product_id"]: p for p in filtered}
selected_id = st.sidebar.selectbox(
    "Choose a product (type to search)",
    options=list(by_id.keys()),
    format_func=lambda pid: f"{by_id[pid]['name']}  —  {by_id[pid]['price']:g} {CURRENCY}",
)

selected = by_id[selected_id]
left, right = st.columns([1, 3])
with left:
    st.subheader("Selected product")
    product_card(selected)
with right:
    with st.expander("Embedded text for this product"):
        doc = collection.get(ids=[str(selected_id)], include=["documents"])["documents"][0]
        st.text(doc)

st.divider()

recs = recommend(collection, selected_id, TOP_K)


def show_grid(items: list[dict]) -> None:
    for row_start in range(0, len(items), 5):
        cols = st.columns(5)
        for col, rec in zip(cols, items[row_start : row_start + 5]):
            with col:
                product_card(rec, show_similarity=True)


same_items = [r for r in recs if r["group"] == "same"]
related_items = [r for r in recs if r["group"] == "related"]

st.subheader(f"Similar products ({len(same_items)})")
st.caption("Same type as the selected product")
show_grid(same_items)

st.divider()
st.subheader(f"You may also need ({len(related_items)})")
st.caption("Related products of a different type (accessories, complements)")
show_grid(related_items)
