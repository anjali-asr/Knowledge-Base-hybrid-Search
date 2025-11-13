# Hybrid Retrieval Knowledge Base (Node.js)

This repository contains a simple, self-contained implementation of a knowledge-base with hybrid search (semantic + full-text) using Node.js and a small Python helper for embeddings.

---

## Files

- `server.js` — Node.js Express server (main API)
- `embed.py` — Python script that returns embeddings using `sentence-transformers` (all-MiniLM-L6-v2)
- `package.json` — Node dependencies and start scripts
- `README.md` — setup instructions, scoring explanation, and assumptions
- `postman_collection.json` — example Postman collection for API testing
- `db.json` — persisted documents (created at runtime)

---

## Setup Instructions

### Requirements
- Node.js (v14+)
- Python 3.8+
- `pip` for Python package installation

### 1. Install Node dependencies
```bash
npm install
```

### 2. Install Python dependencies
```bash
python3 -m pip install --upgrade pip
python3 -m pip install sentence-transformers torch --extra-index-url https://download.pytorch.org/whl/cpu
```

> The `sentence-transformers` package will automatically download the `all-MiniLM-L6-v2` model on the first run.

### 3. Run the server
```bash
npm start
```
Server will start at `http://localhost:3000`.

---

## API Endpoints

### 1. **POST /knowledgebase**
Add or update a document in the knowledge base.

**Request Body:**
```json
{
  "id": "optional-id",
  "title": "Document Title",
  "content": "The content of the document.",
  "tags": ["optional", "tags"]
}
```

**Response:**
```json
{ "ok": true, "id": "auto-generated-id" }
```

---

### 2. **POST /query**
Query the knowledge base using hybrid search (semantic + lexical).

**Request Body:**
```json
{
  "query": "your search text",
  "k": 5,
  "alpha": 0.5
}
```

- `k` → number of top results to return (default = 5)
- `alpha` → weight for semantic vs lexical scores (default = 0.5)

**Response Example:**
```json
{
  "query": "node backend",
  "k": 5,
  "alpha": 0.5,
  "results": [
    {
      "id": "abc123",
      "title": "Node.js Basics",
      "snippet": "...Node.js is a JavaScript runtime...",
      "score": 0.89,
      "semantic_score": 0.92,
      "lexical_score": 0.86,
      "tags": ["javascript", "backend"]
    }
  ]
}
```

---

### 3. **DELETE /knowledgebase/:id**
Remove a document from the knowledge base.

**Example:**
```
DELETE http://localhost:3000/knowledgebase/abc123
```

---

## Explanation of Scoring Strategy

The hybrid ranking combines **semantic similarity** (from embeddings) and **lexical similarity** (from BM25-like TF-IDF).

1. **Lexical Search (Lunr.js):**
   - Each document is indexed by its title, content, and tags.
   - A query is matched using TF-IDF scoring similar to BM25.
   - The raw Lunr scores are min–max normalized into a `[0, 1]` range.

2. **Semantic Search (Sentence Embeddings):**
   - Each document and query are converted into dense vectors using the `all-MiniLM-L6-v2` model.
   - We calculate cosine similarity between the query vector and each document vector.
   - These similarities are also normalized into a `[0, 1]` range.

3. **Hybrid Combination:**
   - The final hybrid score is a weighted combination of normalized scores:
     ```
     final_score = a * semantic_score + (1 - a) * lexical_score
     ```
   - The `alpha (a)` parameter controls the importance of semantic similarity (default = 0.5).
     - If a = 1 → purely semantic search.
     - If a = 0 → purely lexical search.

4. **Sorting:**
   - All documents are ranked by `final_score` in descending order.
   - Top-K (`k`) documents are returned with snippet highlights.

This method balances keyword relevance with semantic meaning — ensuring better search quality for both exact matches and paraphrased queries.

---

## Assumptions & Notes
- Storage is in-memory with JSON persistence (`db.json`).
- Embeddings are generated via Python per request — simple but not optimal for scale.
- For production, you can replace Lunr with Elasticsearch and use FAISS or Annoy for vector search.
- Designed for clarity, simplicity, and easy extension.

---

## Postman Collection
Import `postman_collection.json` in Postman to test all endpoints interactively.

You can add multiple documents, run hybrid queries with different `alpha` values, and experiment with semantic vs lexical weighting.
