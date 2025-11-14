# app/schemas.py
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

class RecommendRequest(BaseModel):
    query: str
    filters: Optional[Dict[str, Any]] = None  # e.g., {"main_category": "AMAZON FASHION", "store":"GiveGift"}
    top_k: Optional[int] = 10
    rerank: Optional[bool] = True

class ProductOut(BaseModel):
    id: str
    title: str
    score: float
    metadata: Optional[Dict[str, Any]] = None

class RecommendResponse(BaseModel):
    query: str
    parsed: Dict[str, Any]
    results: List[ProductOut]
