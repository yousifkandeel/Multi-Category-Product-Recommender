# Product Recommender

A product recommendation system built with Python. It reads product metadata, turns each product into a vector with a local embedding model, stores the vectors in a vector database, and recommends similar products through a simple web interface.

- **Embeddings:** [Ollama](https://ollama.com) with `bge-m3` (~0.6B parameters, multilingual, works well with Arabic)
- **Vector database:** ChromaDB (local, persistent, cosine similarity)
- **Interface:** Streamlit

---

## What it does

1. Reads the products from `data/response.json`.
2. Builds one text per product from: name, brand, category, subcategory, sub-sub categories, price and description.
3. Embeds each text with `bge-m3` through Ollama.
4. Saves the vectors and product metadata in ChromaDB (`data/chromadb`).
5. In the interface you pick a product and get **10 recommendations**, each with its similarity value:
   - **5 similar products** of the same type (for example, other power banks).
   - **5 related products** of a different type (for example, a charger, earbuds or a cable).

---

## Project structure

```
product_recommender/
├── app.py              # Streamlit interface
├── build_index.py      # Embeds all products and saves them in ChromaDB
├── recommender.py      # Similarity search (same-type + related items)
├── embedder.py         # Calls the Ollama embedding API
├── products.py         # Loads the JSON, cleans HTML, builds the embedded text
├── config.py           # All settings
├── requirements.txt
└── data/
    ├── response.json   # Input products
    └── chromadb/       # Created by build_index.py (the vector database)
```

Everything (data, vector database) stays inside the project folder.

---

## Requirements

- **Python 3.12** (3.11 also works). Very new versions such as 3.15 are not supported yet because some packages (numpy, chromadb) do not have prebuilt files for them.
- **Ollama** installed and running, with the `bge-m3` model.

---

## Setup (Windows, VS Code terminal)

```
py -3.12 -m venv venv
venv\Scripts\activate
python --version
python -m pip install --upgrade pip
pip install -r requirements.txt
ollama pull bge-m3
```

The `python --version` check should print `Python 3.12.x` before you install the packages.

In VS Code, select the interpreter inside `venv` with `Ctrl+Shift+P` > "Python: Select Interpreter".

---

## Usage

### 1. Build the index

Make sure Ollama is running, then:

```
python build_index.py --reset
```

This embeds every product and stores it in ChromaDB. For about 900 products it takes a few minutes. Use `--reset` to rebuild from scratch. Without it, products are added or updated in place.

### 2. Start the interface

```
streamlit run app.py
```

It opens at http://localhost:8501. If Streamlit asks for an email on the first run, just press Enter.

In the sidebar, filter by category if you want, then choose a product (you can type to search). The page shows the selected product, then the two groups of recommendations with their similarity values.

### 3. Test from the terminal (optional)

```
python recommender.py 917
```

Prints the 10 recommendations for product ID `917` with group, similarity, price and name.

---

## How the recommendations work

- **Similarity:** the collection uses cosine distance, so `similarity = 1 - distance`. A value of 1.0 means the vectors point in the same direction. The interface shows it as a score and a percentage.
- **Product type:** the sub-sub category of a product (for example `باور بانك`) is its type. Products without one fall back to their subcategory.
- **Similar products (5):** the most similar products that share the selected product's type.
- **Related products (5):** the most similar products of a *different* type, taken from the same category when possible. At most 2 come from the same type, so the results are varied.
- **Gaps:** if one group has too few products, the other group fills in so there are still 10 results.

Note that numbers like price have little weight in a text embedding, so recommendations follow what the product is more than what it costs.

---

## Settings (`config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `DATA_FILE` | `data/response.json` | Input products file |
| `CHROMA_DIR` | `data/chromadb` | Where the vector database is saved |
| `COLLECTION_NAME` | `products` | ChromaDB collection name |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama address |
| `EMBED_MODEL` | `bge-m3` | Embedding model |
| `BATCH_SIZE` | `32` | Products embedded per request |
| `TOP_K` | `10` | Total recommendations |
| `N_SAME_TYPE` | `5` | How many are same-type products |
| `CANDIDATE_POOL` | `300` | Nearest neighbours examined before splitting into groups |
| `MAX_PER_TYPE_RELATED` | `2` | Max related items from one type (use `1` for maximum variety) |
| `CURRENCY` | `EGP` | Currency shown in the interface and embedded text |

If you change how the embedded text is built (`products.py`) or the embedding model, rebuild with `python build_index.py --reset`.

---

## Troubleshooting

**`numpy` fails with "Unknown compiler(s)" during `pip install`**
Your Python version is too new, so pip tries to compile numpy. Recreate the venv with Python 3.12 (see Setup).

**"Index not found. Run `python build_index.py` first."**
The index has not been built yet. Run `python build_index.py --reset`.

**"Cannot reach Ollama" or "Model 'bge-m3' not found"**
Start Ollama, and run `ollama pull bge-m3`.

**Recommendations look wrong for one product**
Check the product's category and sub-sub category in the JSON. The type grouping depends on them. About 37 products in the current file have no category, so their related items can come from any category.

---

## Data format

Each product in `data/response.json` (under the `data` key) is expected to have at least: `id`, `name`, `short_description` (HTML is allowed), `price_after`, `price_before`, `brand`, `category`, `subcategory`, `subsubcategories` (a list of objects with `name`) and `images`.
