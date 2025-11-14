# scripts/embed_upsert.py
import os
import json
import time
from tqdm import tqdm
from dotenv import load_dotenv
import openai
import pinecone
from pathlib import Path

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENV")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "fashion-products")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "global")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "128"))
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
DATA_PATH = os.getenv("DATA_PATH", "data/products.jsonl")

openai.api_key = OPENAI_API_KEY
pinecone.init(api_key=PINECONE_API_KEY, environment=PINECONE_ENV)
index = pinecone.Index(INDEX_NAME)

def make_text_for_embedding(item):
    # Build a compact textual representation. Adjust fields as needed.
    title = item.get("title", "")
    desc = " ".join(item.get("description", [])) if isinstance(item.get("description", []), list) else item.get("description","")
    features = " ".join(item.get("features", [])) if isinstance(item.get("features", []), list) else ""
    store = item.get("store", "")
    categories = " ".join(item.get("categories", [])) if item.get("categories") else ""
    return " ".join([title, desc, features, store, categories]).strip()

def stream_products(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    with p.open("r", encoding="utf8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            yield json.loads(line)

def batch_iterable(iterable, batch_size):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch

def get_embeddings(texts):
    # texts: list[str]
    # OpenAI embeddings: we can batch them in one call
    resp = openai.Embeddings.create(model=EMBED_MODEL, input=texts)
    # resp.data is list of objects
    return [r["embedding"] for r in resp["data"]]

def main():
    products = stream_products(DATA_PATH)
    total = 0
    for batch in batch_iterable(products, BATCH_SIZE):
        texts = [make_text_for_embedding(p) for p in batch]
        # get embeddings
        embeddings = get_embeddings(texts)
        # build upsert payload for Pinecone
        upsert_items = []
        for p, emb in zip(batch, embeddings):
            # choose a unique id: prefer parent_asin or generate
            product_id = p.get("parent_asin") or p.get("asin") or p.get("id") or str(hash(p.get("title","")))+"-"+str(total)
            metadata = {
                "title": p.get("title"),
                "store": p.get("store"),
                "main_category": p.get("main_category"),
                "price": p.get("price"),
                "average_rating": p.get("average_rating"),
                "rating_number": p.get("rating_number"),
                # store a little sample of images
                "thumb": p.get("images",[{}])[0].get("thumb") if p.get("images") else None,
            }
            upsert_items.append((product_id, emb, metadata))
            total += 1

        # upsert to Pinecone
        # Pinecone upsert expects list of dict-like or tuples
        index.upsert(vectors=upsert_items, namespace=NAMESPACE)
        tqdm.write(f"Upserted batch, total so far: {total}")
        # optional small sleep to avoid rate spikes
        time.sleep(0.1)

    print("Done upserting all products.")

if __name__ == "__main__":
    main()
