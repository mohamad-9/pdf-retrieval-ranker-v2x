from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.eval_runner import run_eval
from src.eval_metrics import compute_diagnostics
from src.retrieval_service import build_index, query_index
from src.answer_service import answer_llm_question, answer_question

from src.index_store import load_index
from src.embedder import Embedder
from src.config import load_settings


app = FastAPI(
    title="pdf-retrieval-ranker-v2x API",
    version="0.1.0",
    description="Thin API wrapper for deterministic retrieval workflows.",
)


class BuildIndexRequest(BaseModel):
    config_path: str = "configs/config.yaml"


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question to retrieve evidence for.")
    top_k: int = Field(default=10, ge=0, description="0 returns all ranked chunks.")
    show_full_first_n: int = Field(default=1, ge=0)
    config_path: str = "configs/config.yaml"


class EvalRequest(BaseModel):
    config_path: str = "configs/config.yaml"
    questions_path: str = "data/questions.json"
    out_path: str = "outputs/eval_results.json"
    top_k: int = Field(default=10, ge=0)


class EvalSummaryRequest(BaseModel):
    eval_path: str = "outputs/eval_results.json"


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1)
    config_path: str = "configs/config.yaml"


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.get("/health")
def health(config_path: str = "configs/config.yaml") -> dict:
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    chunks_path = project_root / "outputs" / "index_chunks.json"
    emb_path = project_root / "outputs" / "index_embeddings.npy"

    chunks_ok = chunks_path.exists()
    emb_ok = emb_path.exists()

    # Default degraded; flip to ok only when both index files load
    status = "degraded"
    chunks_loaded = False

    if chunks_ok and emb_ok:
        try:
            chunks, _ = load_index()
            chunks_loaded = len(chunks) > 0
            status = "ok"
        except Exception:
            chunks_loaded = False

    return {
        "status": status,
        "index_ready": bool(chunks_ok and emb_ok and chunks_loaded),
        "chunks_loaded": chunks_loaded,
        "embeddings_loaded": emb_ok,
    }









@app.post("/build-index")
def build_index_endpoint(payload: BuildIndexRequest | None = None) -> dict:
    body = payload or BuildIndexRequest()
    try:
        result = build_index(config_path=body.config_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "success": True,
        "chunks": result["chunks"],
        "embeddings_shape": result["embeddings_shape"],
        "index_chunks_path": result["index_chunks_path"],
        "index_embeddings_path": result["index_embeddings_path"],
    }


@app.get("/readyz")
def readyz(config_path: str = "configs/config.yaml") -> dict:
    try:
        chunks, emb = load_index()
        if len(chunks) == 0 or emb.size == 0:
            raise RuntimeError("Index is empty.")

        cfg = load_settings(config_path)
        embedder = Embedder(
            model_name=cfg.embedding_model,
            device=cfg.device,
            batch_size=cfg.batch_size,
            normalize=cfg.normalize_embeddings,
        )
        _ = embedder.embed_query("readyz-check")

        return {"ready": True, "chunks": len(chunks)}
    except Exception as exc:
        return {"ready": False, "error": str(exc)}


@app.post("/query")
def query_endpoint(payload: QueryRequest) -> dict:
    try:
        return query_index(
            config_path=payload.config_path,
            question=payload.question,
            top_k=payload.top_k,
            show_full_first_n=payload.show_full_first_n,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/eval")
def eval_endpoint(payload: EvalRequest | None = None) -> dict:
    body = payload or EvalRequest()
    try:
        eval_payload = run_eval(
            config_path=body.config_path,
            questions_path=body.questions_path,
            out_path=body.out_path,
            top_k=body.top_k,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "success": True,
        "total_questions": len(eval_payload.get("results", [])),
        "output_path": body.out_path,
    }


@app.post("/eval/summary")
def eval_summary_endpoint(payload: EvalSummaryRequest | None = None) -> dict:
    body = payload or EvalSummaryRequest()
    try:
        diagnostics = compute_diagnostics(body.eval_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"diagnostics": diagnostics}


@app.post("/answer")
def answer_endpoint(payload: AnswerRequest) -> dict:
    try:
        return answer_question(
            config_path=payload.config_path,
            question=payload.question,
            top_k=payload.top_k,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/answer_llm")
def answer_llm_endpoint(payload: AnswerRequest) -> dict:
    try:
        return answer_llm_question(
            config_path=payload.config_path,
            question=payload.question,
            top_k=payload.top_k,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
