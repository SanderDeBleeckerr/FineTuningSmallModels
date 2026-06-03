import json
import os
import time
import chromadb
import requests
from pathlib import Path

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
EMBED_MODEL = "nomic-embed-text"
CHROMA_PATH = os.getenv("CHROMA_PATH", "/data/chroma")
DOCS_PATH = os.getenv("DOCS_PATH", "/kb/docs/Raw")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def wait_for_ollama(retries: int = 30, delay: int = 5) -> None:
    for i in range(retries):
        try:
            r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        print(f"Waiting for Ollama ({i+1}/{retries})…")
        time.sleep(delay)
    raise RuntimeError("Ollama did not become ready in time")


def wait_for_embed_model(retries: int = 60, delay: int = 10) -> None:
    """nomic-embed-text may still be pulling when this runs."""
    for i in range(retries):
        try:
            r = requests.post(
                f"{OLLAMA_URL}/api/embeddings",
                json={"model": EMBED_MODEL, "prompt": "test"},
                timeout=30,
            )
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        print(f"Waiting for {EMBED_MODEL} ({i+1}/{retries})…")
        time.sleep(delay)
    raise RuntimeError(f"{EMBED_MODEL} did not become available in time")


def embed(text: str) -> list:
    r = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["embedding"]


def chunk_text(text: str) -> list:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + CHUNK_SIZE])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return [c for c in chunks if c.strip()]


def ingest() -> int:
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection("vida_docs")

    if collection.count() > 0:
        print(f"Collection already has {collection.count()} chunks — skipping ingest.")
        return collection.count()

    wait_for_ollama()
    wait_for_embed_model()

    docs_dir = Path(DOCS_PATH)
    doc_files = sorted(docs_dir.glob("*.raw.json"))
    print(f"Ingesting {len(doc_files)} documents from {docs_dir}")

    ids, embeddings, documents, metadatas = [], [], [], []

    for doc_file in doc_files:
        with open(doc_file, encoding="utf-8") as f:
            doc = json.load(f)

        text = doc.get("text", "")
        doc_id = doc.get("doc_id", doc_file.stem)
        title = doc.get("title", "")
        chunks = chunk_text(text)
        print(f"  {doc_id}: {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            ids.append(f"{doc_id}__{i}")
            embeddings.append(embed(chunk))
            documents.append(chunk)
            metadatas.append({"doc_id": doc_id, "title": title, "chunk_index": i})

    # Batch upsert in groups of 50
    batch = 50
    for i in range(0, len(ids), batch):
        collection.add(
            ids=ids[i : i + batch],
            embeddings=embeddings[i : i + batch],
            documents=documents[i : i + batch],
            metadatas=metadatas[i : i + batch],
        )

    total = collection.count()
    print(f"Ingest complete — {total} chunks indexed.")
    return total


if __name__ == "__main__":
    ingest()
