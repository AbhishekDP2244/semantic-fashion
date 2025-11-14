# Semantic Fashion Recommendation Microservice (FastAPI + Pinecone + OpenAI)

This project provides a **scalable semantic recommendation engine** for e-commerce
fashion data using:

- FastAPI  
- OpenAI GPT + Embeddings  
- Pinecone Vector DB  
- Redis Caching  
- Batched embedding scripts  
- Hybrid retrieval pipeline (metadata filter + vector search + optional reranking)

Designed for **large datasets (millions+ items)**.

---

# 📁 Project Structure

project-root/
│── src/
│ ├── main.py # FastAPI service
│ ├── embeddings_precompute.py # Batch embed dataset
│ ├── embeddings_upsert.py # Upsert to Pinecone
│ ├── recommender.py # Hybrid retrieval logic
│ ├── pinecone_client.py # Pinecone helper
│ ├── config.py # Env variables
│ ├── utils.py # Helper utilities
│── requirements.txt
│── README.md


---

# 🔧 Requirements

- Python **3.12.x**  
- A Pinecone account  
- OpenAI API Key  
- Redis running locally or remote

---

# ▶️ Installation

### Create virtual environment (Windows, Python 3.12.9)
python -m venv venv
venv\Scripts\activate


### Install dependencies
pip install -r requirements.txt



### Set environment variables
Create a `.env` file:

OPENAI_API_KEY=your-key
PINECONE_API_KEY=your-key
PINECONE_INDEX=fashion-semantic-index
REDIS_HOST=localhost
REDIS_PORT=6379


---

# 🧩 Dataset Format (.jsonl)
Example record:

{
"main_category": "AMAZON FASHION",
"title": "YUEDGE Men's Moisture Control Socks",
"average_rating": 4.6,
"description": [],
"features": [],
"price": null,
"images": [...],
"parent_asin": "B08BHN9PK5"
}

Put your dataset at:
data/products.jsonl


---

# 🚀 Step 1: Precompute Embeddings (batched)

python src/embeddings_precompute.py


This will create:

data/embeddings/products_embeddings.jsonl


---

# 🚀 Step 2: Upsert to Pinecone

python src/embeddings_upsert.py


This uploads all embeddings + metadata to your Pinecone index.

---

# 🚀 Step 3: Run FastAPI Server

uvicorn src.main:app --reload


Test:

POST http://127.0.0.1:8000/recommend

{
"query": "I need something for the beach in summer"
}



---

# ⚙️ Architecture Overview

User Query → Query Parser (LLM) → Embedding → Pinecone ANN Search → Optional Rerank → Redis Cache → Response


- Redis caches repeated queries  
- Pinecone handles vector search for millions of products  
- FastAPI is stateless and scalable  

---

# ✨ Features

- Batched embedding to reduce OpenAI cost
- Metadata filtering (category, rating, etc.)
- Hybrid search (vector + filters)
- Caching with Redis
- Clean modular design
- Scales to 10M+ items using Pinecone HNSW/PQ

---

# 🛠️ To-Do (Optional Enhancements)

- Add multi-region replication  
- Implement A/B testing for ranking  
- Add front-end demo with React  
- Personalization (user history)  
