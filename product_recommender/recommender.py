"""Step 2: similarity search over the stored embeddings (same-type + related items)."""
import sys

import chromadb

from config import (
    CANDIDATE_POOL, CHROMA_DIR, COLLECTION_NAME,
    MAX_PER_TYPE_RELATED, N_SAME_TYPE, TOP_K,
)


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(COLLECTION_NAME)


def list_products(collection) -> list[dict]:
    """All products (metadata only), sorted by name."""
    res = collection.get(include=["metadatas"])
    return sorted(res["metadatas"], key=lambda m: m["name"])


def product_types(meta: dict) -> set[str]:
    """
    The 'kind' of a product, e.g. {'باور بانك'}. Uses the sub-sub categories;
    if a product has none, falls back to its subcategory.
    """
    subs = {s.strip() for s in meta.get("subsubcategories", "").split(",") if s.strip()}
    if subs:
        return subs
    return {meta["subcategory"]} if meta.get("subcategory") else set()


def recommend(collection, product_id: int, k: int = TOP_K, n_same: int = N_SAME_TYPE) -> list[dict]:
    """
    Returns k products, each with 'similarity' (cosine) and 'group':
      - 'same'    : n_same most similar products of the SAME type (e.g. other power banks)
      - 'related' : k - n_same most similar products of a DIFFERENT type, taken from the same
                    category (e.g. chargers, earbuds, covers), at most MAX_PER_TYPE_RELATED per type.
    If one group runs short, the other group fills the gap so you still get k results.
    """
    got = collection.get(ids=[str(product_id)], include=["embeddings", "metadatas"])
    if got["embeddings"] is None or len(got["embeddings"]) == 0:
        raise KeyError(f"Product {product_id} not found in the index")
    query_vec = [float(x) for x in got["embeddings"][0]]
    src = got["metadatas"][0]
    src_types = product_types(src)

    pool_size = min(CANDIDATE_POOL, collection.count())
    res = collection.query(
        query_embeddings=[query_vec],
        n_results=pool_size,
        include=["metadatas", "distances"],
    )
    # candidates, already sorted by similarity (best first), without the product itself
    cands = [
        {**m, "similarity": 1.0 - d}
        for m, d in zip(res["metadatas"][0], res["distances"][0])
        if m["product_id"] != product_id
    ]

    def same_type(c):
        return bool(src_types & product_types(c))

    same = [c for c in cands if same_type(c)]
    other = [c for c in cands if not same_type(c)]

    # related: prefer the same category, limit repeats of the same type for variety
    def pick_related(pool, limit):
        picked, per_type = [], {}
        for c in pool:
            key = tuple(sorted(product_types(c)))
            if per_type.get(key, 0) >= MAX_PER_TYPE_RELATED:
                continue
            per_type[key] = per_type.get(key, 0) + 1
            picked.append(c)
            if len(picked) == limit:
                break
        return picked

    n_related = k - n_same
    same_cat = [c for c in other if src.get("category") and c["category"] == src["category"]]
    related = pick_related(same_cat, n_related)
    if len(related) < n_related:  # not enough in the category -> relax to any category
        rest = [c for c in other if c not in related]
        related += pick_related(rest, n_related - len(related))

    same_top = same[:n_same]
    # fill any gap so the total stays k
    if len(same_top) < n_same:
        extra = [c for c in other if c not in related][: n_same - len(same_top)]
        related += extra
    elif len(related) < n_related:
        same_top = same[: n_same + (n_related - len(related))]

    out = [{**c, "group": "same"} for c in same_top] + [{**c, "group": "related"} for c in related]
    return out[:k]


if __name__ == "__main__":
    # Quick terminal test:  python recommender.py 917
    col = get_collection()
    pid = int(sys.argv[1]) if len(sys.argv) > 1 else list_products(col)[0]["product_id"]
    for i, r in enumerate(recommend(col, pid), 1):
        print(f"{i:>2}. [{r['group']:<7}] {r['similarity']:.4f}  {r['price']:g}  {r['name'][:60]}")
