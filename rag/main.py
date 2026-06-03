import os
import threading
import requests
import chromadb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ingest import ingest, CHROMA_PATH, OLLAMA_URL, EMBED_MODEL

app = FastAPI(title="ViDA RAG service")

MODELS = ["phi3", "llama3", "gemma2"]
FT_INFERENCE_URL = os.getenv("FT_INFERENCE_URL", "http://ft_inference:8001")
DISTANCE_THRESHOLD = float(os.getenv("RAG_DISTANCE_THRESHOLD", "0.5"))
SYSTEM_PROMPT = os.getenv(
    "RAG_SYSTEM_PROMPT",
    "Expert on EU VAT (ViDA) regulations. Concise, factual answers.",
)

_chroma = chromadb.PersistentClient(path=CHROMA_PATH)
_collection = _chroma.get_or_create_collection("vida_docs")

def _background_ingest():
    try:
        ingest()
    except Exception as exc:
        print(f"[ingest] ERROR: {exc}")


threading.Thread(target=_background_ingest, daemon=True).start()


class QueryRequest(BaseModel):
    question: str
    model: str = "phi3"
    use_rag: bool = True
    use_ft: bool = False
    top_k: int = 8 


class SourceChunk(BaseModel):
    text: str
    doc_id: str
    chunk_index: int
    distance: float


class QueryResponse(BaseModel):
    answer: str
    model: str
    use_rag: bool
    use_ft: bool
    sources: list[SourceChunk]


def _embed(text: str) -> list:
    r = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["embedding"]


def _retrieve(question: str, top_k: int) -> list[SourceChunk]:
    if _collection.count() == 0:
        return []
    q_emb = _embed(question)
    res = _collection.query(query_embeddings=[q_emb], n_results=top_k * 2)

    chunks = [
        SourceChunk(
            text=doc,
            doc_id=meta.get("doc_id", ""),
            chunk_index=meta.get("chunk_index", 0),
            distance=dist,
        )
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]

    high_quality = [c for c in chunks if c.distance < DISTANCE_THRESHOLD]
    deduplicated = []
    for chunk in high_quality[:top_k]:
        if deduplicated:
            last = deduplicated[-1]
            if (chunk.doc_id == last.doc_id and
                abs(chunk.chunk_index - last.chunk_index) <= 1):
                continue
        deduplicated.append(chunk)

    return deduplicated[:top_k]


def _generate_base(question: str, model: str, context: str) -> str:
    system = SYSTEM_PROMPT

    if context:
        max_context_chars = 4000
        context_truncated = context[:max_context_chars]
        prompt = (
            f"{system}\n\n"
            f"References:\n{context_truncated}\n\n"
            f"Q: {question}\nA:"
        )
    else:
        prompt = (
            f"{system}\n\n"
            f"Q: {question}\nA:"
        )

    r = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["response"].strip()


def _generate_ft(question: str, model: str, context: str) -> str:
    if context:
        max_context_chars = 4000
        context = context[:max_context_chars]

    r = requests.post(
        f"{FT_INFERENCE_URL}/generate",
        json={"question": question, "model": model, "context": context},
        timeout=600,
    )
    r.raise_for_status()
    return r.json()["answer"]


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if req.model not in MODELS:
        raise HTTPException(400, f"model must be one of {MODELS}")

    sources = _retrieve(req.question, req.top_k) if req.use_rag else []
    context = "\n\n---\n\n".join(s.text for s in sources)

    if req.use_ft:
        answer = _generate_ft(req.question, req.model, context)
    else:
        answer = _generate_base(req.question, req.model, context)

    return QueryResponse(
        answer=answer,
        model=req.model,
        use_rag=req.use_rag,
        use_ft=req.use_ft,
        sources=sources,
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "docs_indexed": _collection.count(),
        "distance_threshold": DISTANCE_THRESHOLD,
        "system_prompt": SYSTEM_PROMPT,
    }
