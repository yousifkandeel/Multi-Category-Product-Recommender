"""Thin wrapper around the local Ollama embedding API."""
import requests

from config import EMBED_MODEL, OLLAMA_URL


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts with bge-m3 through Ollama and return one vector per text."""
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": texts},
            timeout=300,
        )
    except requests.ConnectionError as e:
        raise SystemExit(
            f"Cannot reach Ollama at {OLLAMA_URL}. Is Ollama running? ({e})"
        )
    if r.status_code == 404:
        raise SystemExit(f"Model '{EMBED_MODEL}' not found. Run: ollama pull {EMBED_MODEL}")
    r.raise_for_status()
    return r.json()["embeddings"]
