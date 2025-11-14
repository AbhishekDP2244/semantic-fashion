# scripts/incremental_upsert.py
import os, openai, pinecone, json
from dotenv import load_dotenv
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")
pinecone.init(api_key=os.getenv("PINECONE_API_KEY"), environment=os.getenv("PINECONE_ENV"))
index = pinecone.Index(os.getenv("PINECONE_INDEX_NAME"))

EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "global")

def make_text_for_embedding(item):
    title = item.get("title", "")
    desc = " ".join(item.get("description", [])) if isinstance(item.get("description", []), list) else item.get("description","")
    features = " ".join(item.get("features", [])) if isinstance(item.get("features", []), list) else ""
    return " ".join([title, desc, features]).strip()

def upsert_product(item):
    text = make_text_for_embedding(item)
    emb = openai.Embeddings.create(model=EMBED_MODEL, input=text).data[0].embedding
    product_id = item.get("parent_asin") or item.get("asin") or item.get("id")
    if not product_id:
        raise ValueError("product id missing")
    metadata = {
        "title": item.get("title"),
        "store": item.get("store"),
        "main_category": item.get("main_category"),
    }
    index.upsert([(product_id, emb, metadata)], namespace=NAMESPACE)

# Example usage: read a single JSON item and upsert
if __name__ == "__main__":
    import sys
    item = json.loads(sys.stdin.read())
    upsert_product(item)
