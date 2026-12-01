"""
Step 1: read products -> build text -> embed with Ollama bge-m3 -> save in ChromaDB.

Usage:
    python build_index.py            # add/update all products (upsert)
    python build_index.py --reset    # delete the collection first and rebuild
"""
import argparse

import chromadb

from config import BATCH_SIZE, CHROMA_DIR, COLLECTION_NAME, DATA_FILE
from embedder import embed_texts
from products import build_metadata, build_text, load_products


def main(reset: bool) -> None:
    products = load_products()
    print(f"Loaded {len(products)} products from {DATA_FILE}")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            print("Old collection deleted.")
        except Exception:
            pass

    # cosine space -> distance = 1 - cosine similarity
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    for start in range(0, len(products), BATCH_SIZE):
        batch = products[start : start + BATCH_SIZE]
        texts = [build_text(p) for p in batch]
        vectors = embed_texts(texts)

        collection.upsert(
            ids=[str(p["id"]) for p in batch],
            embeddings=vectors,
            documents=texts,
            metadatas=[build_metadata(p) for p in batch],
        )
        print(f"Embedded {min(start + BATCH_SIZE, len(products))}/{len(products)}")

    print(f"Done. Collection '{COLLECTION_NAME}' now holds {collection.count()} products.")
    print(f"Stored at: {CHROMA_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="rebuild the collection from scratch")
    main(ap.parse_args().reset)
