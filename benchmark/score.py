import argparse
import json
import time
from pathlib import Path

import anthropic
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

SCORE_PROMPT_WITH_REF = """You are an impartial evaluator of answers about EU VAT regulations.

Question: {question}

Reference answer (ground truth): {reference}

Candidate answer: {answer}

Rate the candidate answer on a scale of 1 to 5:
  1 = completely wrong or irrelevant
  2 = partially correct but missing key facts
  3 = mostly correct with minor gaps
  4 = correct and complete
  5 = correct, complete, and well-explained

Respond with ONLY a single integer (1, 2, 3, 4, or 5). No explanation."""

SCORE_PROMPT_NO_REF = """You are an impartial evaluator of answers about EU VAT regulations.

Question: {question}

Candidate answer: {answer}

Rate the candidate answer on a scale of 1 to 5:
  1 = completely irrelevant or nonsensical
  2 = vaguely related but factually weak
  3 = plausible and on-topic
  4 = accurate and informative
  5 = expert-level, accurate, and well-explained

Respond with ONLY a single integer (1, 2, 3, 4, or 5). No explanation."""

JUDGE_SYSTEM = "Reply with a single digit 1-5. Nothing else."


def judge(client: Anthropic, judge_model: str, prompt: str, retries: int = 3) -> int:
    for attempt in range(retries):
        try:
            resp = client.messages.create(
                model=judge_model,
                max_tokens=8,
                system=JUDGE_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.content[0].text.strip()
            for ch in text:
                if ch in "12345":
                    return int(ch)
            return 0
        except (anthropic.APIError, anthropic.APIConnectionError) as e:
            if attempt == retries - 1:
                print(f"  judge failed after {retries} attempts: {e}")
                return 0
            time.sleep(3)
    return 0


def score(results_path: Path, judge_model: str, out_path: Path) -> None:
    client = Anthropic()

    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)

    models = data["models"]
    conditions = data["conditions"]
    keys = [f"{m}_{c}" for m in models for c in conditions]

    scores_per_key: dict[str, list[int]] = {k: [] for k in keys}

    total = len(data["results"]) * len(keys)
    done = 0

    scored_results = []
    for entry in data["results"]:
        scored_entry = {
            "question_id": entry["question_id"],
            "question": entry["question"],
            "reference_answer": entry.get("reference_answer"),
            "scores": {},
        }

        for key in keys:
            response = entry["responses"].get(key, {})
            answer = response.get("answer", "")
            reference = entry.get("reference_answer")

            if reference:
                prompt = SCORE_PROMPT_WITH_REF.format(
                    question=entry["question"], reference=reference, answer=answer
                )
            else:
                prompt = SCORE_PROMPT_NO_REF.format(
                    question=entry["question"], answer=answer
                )

            done += 1
            print(f"[{done}/{total}] scoring {key} / {entry['question_id']}")
            s = judge(client, judge_model, prompt)
            scored_entry["scores"][key] = s
            scores_per_key[key].append(s)

        scored_results.append(scored_entry)

    summary: dict[str, dict] = {}
    for key, vals in scores_per_key.items():
        valid = [v for v in vals if v > 0]
        summary[key] = {
            "mean": round(sum(valid) / len(valid), 2) if valid else None,
            "scores": vals,
        }

    gain = {}
    for model in models:
        base_key = f"{model}_base"
        rag_key = f"{model}_rag"
        if (base_key in summary and rag_key in summary
                and summary[base_key]["mean"] is not None
                and summary[rag_key]["mean"] is not None):
            gain[model] = round(summary[rag_key]["mean"] - summary[base_key]["mean"], 2)

    output = {
        "judge_model": judge_model,
        "results_file": str(results_path),
        "summary": summary,
        "rag_gain_vs_base": gain,
        "per_question": scored_results,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("\n-- Score Summary ----------------------------------")
    print(f"{'Condition':<20} {'Mean Score':>10}")
    print("-" * 33)
    for key, data_ in summary.items():
        mean = data_["mean"]
        print(f"{key:<20} {mean if mean is not None else 'N/A':>10}")

    print("\n-- RAG Gain vs Base -------------------------------")
    for model, g in gain.items():
        arrow = "^" if g > 0 else ("v" if g < 0 else "=")
        print(f"  {model:<12} {arrow} {g:+.2f}")

    print(f"\nScores saved to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        default=str(Path(__file__).parent / "results" / "benchmark_results.json"),
    )
    parser.add_argument("--judge", default="claude-haiku-4-5")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).parent / "results" / "scores.json"),
    )
    args = parser.parse_args()
    score(Path(args.results), args.judge, Path(args.out))


if __name__ == "__main__":
    main()
