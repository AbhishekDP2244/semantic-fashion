# app/parser.py
import os
import openai
import json
from dotenv import load_dotenv
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

PARSER_PROMPT = """
You are a helper that extracts structured search signals from a user query for an e-commerce product search system.
Return valid JSON only with keys:
- keywords: list of important terms for vector search
- occasion: string or null
- season: string or null
- styles: list of styles (casual/formal/sporty/etc.)
- color: list of colors detected
- price_range: {min: float|null, max: float|null}
- category_hint: string or null

User Query: {query}
"""

async def parse(query: str):
    prompt = PARSER_PROMPT.format(query=query)
    resp = openai.ChatCompletion.create(
        model=LLM_MODEL,
        messages=[{"role":"user","content":prompt}],
        temperature=0.0,
        max_tokens=200
    )
    content = resp.choices[0].message['content'].strip()
    # Try to parse JSON out of response
    try:
        parsed = json.loads(content)
    except Exception:
        # fallback: naive parse
        parsed = {
            "keywords": query.split(),
            "occasion": None,
            "season": None,
            "styles": [],
            "color": [],
            "price_range": {"min": None, "max": None},
            "category_hint": None
        }
    return parsed
