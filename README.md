# pdf-retrieval-ranker-v2x

**Retrieval-first RAG system**  
PDF → Chunking → Embeddings → Ranking → Answers  
with an optional local LLM layer (Ollama) that does **not** affect retrieval logic.

---

## 🎯 Goal

Build a production-shaped Retrieval-Augmented Generation (RAG) system with a strict **retrieval-first** philosophy:

- A fixed PDF shipped inside the repository (`data/latest.pdf`)
- Smart chunking (semantic by default)
- Embeddings + similarity ranking
- Deterministic answers by default (no LLM)
- Optional local LLM synthesis using Ollama
- Fully testable and reproducible pipeline

---

## ✨ Key Features

- 📄 Fixed PDF input (no user uploads)
- ✂️ Configurable chunking strategies:
  - semantic
  - paragraph
  - recursive
  - sliding window
- 🔎 Embedding-based ranking over **all chunks**
- ⚖️ Hybrid scoring (semantic + lexical heuristics)
- 🚀 FastAPI endpoints:
  - `POST /query` — retrieval only
  - `POST /answer` — deterministic answer (no LLM)
  - `POST /answer_llm` — optional LLM synthesis (Ollama)
  - `GET /health` — configuration & index health check
- 🧪 Offline evaluation and answer generation
- 🧠 Ollama LLM with:
  - grounded prompts (context-only)
  - strict JSON output
  - automatic fallback if LLM fails

---

## 📁 Project Structure

configs/
config.yaml
data/
latest.pdf
questions.json
answer_key.json
outputs/
answer_suggestions.json
evaluation summaries
src/
api.py
main.py
answer_builder.py
answer_service.py
retrieval_service.py
llm/
tests/
README.md


---

## 🛠 Requirements

- Python 3.11+
- macOS / Linux / Windows
- Ollama (optional, for LLM mode)

---

## ⚙️ Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt






Quick sanity check:
python -m src.main --hello


Configuration

Main configuration file:
configs/config.yaml

Important sections:

data.pdf_path

chunking.strategy

embeddings.model_name

retrieval.default_top_k

llm.enabled


Run FastAPI

source .venv/bin/activate
uvicorn src.api:app --reload
Swagger UI:
http://127.0.0.1:8000/docs


Retrieval Only

POST /query

Returns ranked chunks only (no answer synthesis).
curl -s -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question":"Who published the first version of Python and in what year?","top_k":5}' \
| python -m json.tool


Deterministic Answer (No LLM)
POST /answer

Produces an answer directly from retrieved text.

curl -s -X POST "http://127.0.0.1:8000/answer" \
  -H "Content-Type: application/json" \
  -d '{"question":"Who published the first version of Python and in what year?","top_k":5}' \
| python -m json.tool


Characteristics:

No hallucinations

Fully reproducible

Ideal for evaluation


ffline Answer Generation (No FastAPI)

Generate suggested answers directly from the retrieval pipeline:

source .venv/bin/activate
python -m src.make_answer_suggestions \
  --config configs/config.yaml \
  --questions data/questions.json \
  --out outputs/answer_suggestions.json \
  --top-k 5


Optional Ollama LLM Layer
1️⃣ Install & Run Ollama

ollama pull llama3.2:3b
ollama serve


Verify models:

curl -s http://127.0.0.1:11434/api/tags | head


Enable LLM in config.yaml
llm:
  enabled: true
  provider: "ollama"
  base_url: "http://127.0.0.1:11434"
  model: "llama3.2:3b"
  timeout_s: 60
  max_context_chars: 12000
  temperature: 0.0



Use /answer_llm
curl -s -X POST "http://127.0.0.1:8000/answer_llm" \
  -H "Content-Type: application/json" \
  -d '{"question":"Who published the first version of Python and in what year?","top_k":5}' \
| python -m json.tool


LLM guarantees:

Uses only retrieved context

Strict JSON parsing

Citations always included

Automatic fallback to deterministic answer if LLM fails

Health Check
curl -s "http://127.0.0.1:8000/health?config_path=configs/config.yaml" \
| python -m json.tool
