import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

MODELS = ["phi3", "llama3", "gemma2"]
ALL_CONDITIONS = ["base", "rag", "ft", "ft_rag"]
QUESTIONS_FILE = Path(__file__).parent.parent / "kb" / "secret_questions.json"
GENERAL_FILE = Path(__file__).parent.parent / "kb" / "general_questions.json"


def load_questions() -> list[dict]:
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        questions = json.load(f)

    try:
        with open(GENERAL_FILE, encoding="utf-8") as f:
            general = {q["id"]: q.get("answer") for q in json.load(f)}
        for q in questions:
            if q["id"] in general and general[q["id"]]:
                q["reference_answer"] = general[q["id"]]
    except Exception:
        pass

    return questions


def query(rag_url: str, question: str, model: str, condition: str, retries: int = 3) -> dict:
    use_rag = "rag" in condition
    use_ft = "ft" in condition
    payload = {
        "question": question,
        "model": model,
        "use_rag": use_rag,
        "use_ft": use_ft,
        "top_k": 5,
    }
    for attempt in range(retries):
        try:
            r = requests.post(f"{rag_url}/query", json=payload, timeout=300)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            if attempt == retries - 1:
                return {"answer": f"ERROR: {exc}", "sources": []}
            time.sleep(5)


def wait_for_service(rag_url: str, retries: int = 30, delay: int = 5) -> None:
    print(f"Waiting for RAG service at {rag_url}…", end="", flush=True)
    for _ in range(retries):
        try:
            r = requests.get(f"{rag_url}/health", timeout=5)
            if r.status_code == 200:
                data = r.json()
                print(f" ready ({data.get('docs_indexed', '?')} chunks indexed)")
                return
        except requests.RequestException:
            pass
        print(".", end="", flush=True)
        time.sleep(delay)
    print()
    raise RuntimeError("RAG service not reachable")


def run(rag_url: str, conditions: list[str], out_path: Path) -> None:
    print(f"Starting benchmark against {rag_url}")
    questions = load_questions()
    print(f"Loaded {len(questions)} questions")
    print(f"Models: {MODELS}")
    print(f"Conditions: {conditions}")

    results = []
    total = len(questions) * len(MODELS) * len(conditions)
    done = 0

    for q in questions:
        entry = {
            "question_id": q["id"],
            "category": q.get("category", ""),
            "question": q["question"],
            "reference_answer": q.get("reference_answer"),
            "responses": {},
        }

        for model in MODELS:
            for condition in conditions:
                key = f"{model}_{condition}"
                done += 1
                print(f"[{done}/{total}] {key} — {q['id']}")
                resp = query(rag_url, q["question"], model, condition)
                entry["responses"][key] = {
                    "answer": resp.get("answer", ""),
                    "sources": [
                        s.get("doc_id") if isinstance(s, dict) else s
                        for s in resp.get("sources", [])
                    ],
                }

        results.append(entry)

    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)
        existing_by_id = {r["question_id"]: r for r in existing.get("results", [])}
        for entry in results:
            qid = entry["question_id"]
            if qid in existing_by_id:
                existing_by_id[qid]["responses"].update(entry["responses"])
            else:
                existing_by_id[qid] = entry
        merged_results = list(existing_by_id.values())
        all_conditions = list(
            dict.fromkeys(existing.get("conditions", []) + conditions)
        )
    else:
        merged_results = results
        all_conditions = conditions

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "rag_url": rag_url,
        "models": MODELS,
        "conditions": all_conditions,
        "results": merged_results,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rag-url", default="http://localhost:8000")
    parser.add_argument(
        "--conditions",
        default="base,rag,ft,ft_rag",
        help="Comma-separated conditions to run (default: base,rag,ft,ft_rag)",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).parent / "results" / "benchmark_results.json"),
    )
    args = parser.parse_args()
    conditions = [c.strip() for c in args.conditions.split(",")]
    invalid = [c for c in conditions if c not in ALL_CONDITIONS]
    if invalid:
        parser.error(f"Unknown conditions: {invalid}. Choose from {ALL_CONDITIONS}")
    run(args.rag_url, conditions, Path(args.out))


if __name__ == "__main__":
    main()
