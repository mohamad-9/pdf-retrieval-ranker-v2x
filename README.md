# pdf_retrieval_ranker_v2

Retrieval-first RAG (Phase 1 = retrieval only).

## Goal
Given a fixed PDF in `data/latest.pdf`, rank ALL chunks for any user question using embeddings + cosine similarity.

## Quickstart (Phase 1)
```bash
source .venv/bin/activate
python -m src.main --hello
```

## Answer Usage
Run FastAPI and call `/answer`:
```bash
source .venv/bin/activate
uvicorn src.api:app --reload
curl -s -X POST "http://127.0.0.1:8000/answer" \
  -H "Content-Type: application/json" \
  -d '{"question":"Who published the first version of Python and in what year?","top_k":5}' | python -m json.tool
```

Run offline suggestion generation (no FastAPI server):
```bash
source .venv/bin/activate
python -m src.make_answer_suggestions \
  --config configs/config.yaml \
  --questions data/questions.json \
  --out outputs/answer_suggestions.json \
  --top-k 5
```

## Optional Ollama LLM Layer
Pull and run a local model:
```bash
ollama pull llama3.2:3b
ollama serve
```

Enable LLM mode in `configs/config.yaml`:
```yaml
llm:
  enabled: true
  provider: "ollama"
  base_url: "http://127.0.0.1:11434"
  model: "llama3.2:3b"
  timeout_s: 60
  max_context_chars: 12000
  temperature: 0.0
```

Run API and call `/answer_llm`:
```bash
source .venv/bin/activate
uvicorn src.api:app --reload
curl -s -X POST "http://127.0.0.1:8000/answer_llm" \
  -H "Content-Type: application/json" \
  -d '{"question":"Who published the first version of Python and in what year?","top_k":5}' | python -m json.tool
```
