# app/main.py
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.schemas import RecommendRequest, RecommendResponse, ProductOut
from app.parser import parse as parse_query
from app.recommender import recommend

app = FastAPI(title="Semantic Fashion Recommender")

@app.post("/recommend", response_model=RecommendResponse)
async def recommend_endpoint(req: RecommendRequest):
    # 1. Parse query with LLM (extract keywords / hints)
    parsed = await parse_query(req.query)

    # 2. Perform recommendation
    try:
        results = recommend(req.query, parsed, filters=req.filters or {}, top_k=req.top_k or 10, rerank=req.rerank)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # 3. Build response
    return {
        "query": req.query,
        "parsed": parsed,
        "results": results
    }

# Health
@app.get("/health")
def health():
    return {"status":"ok"}
