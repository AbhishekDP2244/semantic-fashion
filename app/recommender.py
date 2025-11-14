# app/recommender.py
import os
import json
import hashlib
import time
import openai
import pinecone
import redis
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENV")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "global")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
TOP_K_DEFAULT = int(os.getenv("TOP_K", "10"))

openai.api_key = OPENAI_API_KEY
pinecone.init(api_key=PINECONE_API_KEY, environment=PINECONE_ENV)
index = pinecone.Index(INDEX_NAME)
r = redis.from_url(REDIS_URL, decode_responses=True)

def cache_key(query, filters, top_k, rerank):
    key_raw = json.dumps({"q": query, "f": filters or {}, "k": top_k, "rerank": bool(rerank)}, sort_keys=True)
    return "recommend:" + hashlib.sha256(key_raw.encode()).hexdigest()

def embed_text(text):
    resp = openai.Embeddings.create(model=EMBEDDING_MODEL, input=[text])
    return resp['data'][0]['embedding']

def pinecone_filter_from_filters(filters):
    # Convert simple filters dict to Pinecone filter dict; supports equality checks
    if not filters:
        return None
    # Example: {"main_category":"AMAZON FASHION", "store":"GiveGift"}
    return {k: {"$eq": v} for k, v in filters.items() if v is not None}

def search(query_embedding, top_k=TOP_K_DEFAULT, metadata_filter=None):
    # Pinecone query; returns list of vectors with metadata
    query_resp = index.query(vector=query_embedding, top_k=top_k, include_values=False, include_metadata=True, namespace=NAMESPACE, filter=metadata_filter)
    matches = query_resp.get("matches", [])
    results = []
    for m in matches:
        results.append({
            "id": m["id"],
            "score": float(m["score"]),
            "metadata": m.get("metadata", {})
        })
    return results

def rerank_with_llm(user_query, candidates):
    # candidates: list of dicts {id, score, metadata}
    # We'll ask the LLM to score/rank these candidates for the given query
    # keep prompt small; include title and small metadata only
    snippet = []
    for c in candidates:
        title = c["metadata"].get("title", "")
        store = c["metadata"].get("store", "")
        rating = c["metadata"].get("average_rating", "")
        snippet.append(f"ID:{c['id']} | title: {title} | store: {store} | rating: {rating}")

    prompt = f"""
Rank the following candidate products by how well they match the user's request.
User Query: "{user_query}"

Candidates:
{chr(10).join(snippet)}

Return JSON array of objects: [{{"id": "...", "score": float}}] where score is 0-1 (higher is better).
"""
    resp = openai.ChatCompletion.create(
        model=LLM_MODEL,
        messages=[{"role":"user","content":prompt}],
        temperature=0.0,
        max_tokens=500
    )
    content = resp.choices[0].message['content']
    try:
        parsed = json.loads(content)
        # merge into candidates
        score_map = {p["id"]: float(p["score"]) for p in parsed}
        for c in candidates:
            c["rerank_score"] = score_map.get(c["id"], 0.0)
    except Exception:
        # fallback: keep original order and normalize scores
        for i, c in enumerate(candidates):
            c["rerank_score"] = 1.0 - (i / max(1,len(candidates)))
    # sort by rerank_score desc
    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    return candidates

def recommend(query, parsed, filters=None, top_k=TOP_K_DEFAULT, rerank=True, cache_ttl=300):
    key = cache_key(query, filters, top_k, rerank)
    cached = r.get(key)
    if cached:
        return json.loads(cached)

    # build metadata filter based on parsed + filters
    # prefer explicit filters passed from client, fallback to parser.category_hint
    meta_filter = None
    effective_filters = filters or {}
    if not effective_filters and parsed.get("category_hint"):
        effective_filters = {"main_category": parsed["category_hint"]}

    meta_filter = pinecone_filter_from_filters(effective_filters)

    # form a compact embedding input - use parser keywords if available
    embed_text_input = " ".join(parsed.get("keywords") or [query])
    vec = embed_text(embed_text_input)

    # initial ANN search
    candidates = search(vec, top_k=top_k*3, metadata_filter=meta_filter)  # retrieve more for re-rank

    # optional LLM re-rank only on top candidates
    if rerank and candidates:
        candidates = candidates[:min(50,len(candidates))]  # cap re-rank to 50
        candidates = rerank_with_llm(query, candidates)
        final = candidates[:top_k]
    else:
        final = candidates[:top_k]

    # shape output
    out = []
    for c in final:
        out.append({
            "id": c["id"],
            "title": c["metadata"].get("title"),
            "score": float(c.get("rerank_score", c.get("score", 0.0))),
            "metadata": c["metadata"]
        })

    r.set(key, json.dumps(out), ex=cache_ttl)
    return out
