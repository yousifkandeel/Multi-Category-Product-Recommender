"""Central settings. Everything (data, vector DB) lives inside the project folder."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Input products file (same structure as the API response you shared)
DATA_FILE = PROJECT_ROOT / "data" / "response.json"

# Persistent ChromaDB folder (inside the project, no external caches)
CHROMA_DIR = PROJECT_ROOT / "data" / "chromadb"
COLLECTION_NAME = "products"

# Ollama embedding model (bge-m3 is the ~0.6B / 567M multilingual model)
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
BATCH_SIZE = 32

# Recommendation settings
TOP_K = 10
CURRENCY = "EGP"

# Mixed recommendations: N_SAME_TYPE items of the same kind + (TOP_K - N_SAME_TYPE) related items
N_SAME_TYPE = 5
CANDIDATE_POOL = 300          # how many nearest neighbours to look at before splitting
MAX_PER_TYPE_RELATED = 2      # max related items from one type (keeps charger/cover/earbuds variety)
