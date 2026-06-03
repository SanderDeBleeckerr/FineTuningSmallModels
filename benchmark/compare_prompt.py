import json
from pathlib import Path

ROOT = Path(__file__).parent
BASELINE = ROOT / "results" / "scores_fixed.json"            # scoped prompt
NEUTRAL = ROOT / "results" / "scores_neutralprompt.json"     # neutral prompt
OUT_JSON = ROOT / "results" / "prompt_ablation_comparison.json"
OUT_MD = ROOT / "results" / "prompt_ablation_comparison.md"

CONDITIONS = ["base", "rag"]
MODELS = ["phi3", "llama3", "gemma2"]


def main():
    with open(BASELINE, encoding="utf-8") as f:
        scoped_data = json.load(f)
        scoped = scoped_data["summary"]
    with open(NEUTRAL, encoding="utf-8") as f:
        neutral = json.load(f)["summary"]
    judge_model = scoped_data.get("judge_model", "unknown")

    rows = []
    for m in MODELS:
        for c in CONDITIONS:
            key = f"{m}_{c}"
            s = scoped.get(key, {}).get("mean")
            n = neutral.get(key, {}).get("mean")
            delta = None if (s is None or n is None) else round(n - s, 2)
            rows.append({"model": m, "condition": c, "scoped": s, "neutral": n, "delta": delta})

    base_deltas = [r["delta"] for r in rows if r["condition"] == "base" and r["delta"] is not None]
    rag_deltas = [r["delta"] for r in rows if r["condition"] == "rag" and r["delta"] is not None]
    base_mean = round(sum(base_deltas) / len(base_deltas), 2) if base_deltas else None
    rag_mean = round(sum(rag_deltas) / len(rag_deltas), 2) if rag_deltas else None

    out = {
        "description": "Generation-guardrail ablation: scoped (EU VAT expert) vs neutral ('Answer the question.') system prompt.",
        "judge_model": judge_model,
        "rows": rows,
        "mean_delta_base": base_mean,
        "mean_delta_rag": rag_mean,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = []
    lines.append("# Generation-guardrail prompt ablation")
    lines.append("")
    lines.append("Judge model: **phi3**. Higher score = better. Delta = neutral minus scoped.")
    lines.append("Scoped prompt: \"Expert on EU VAT (ViDA) regulations. Concise, factual answers.\"")
    lines.append("Neutral prompt: \"Answer the question.\"")
    lines.append("")
    lines.append("| Model | Condition | Scoped | Neutral | Delta |")
    lines.append("|---|---|---:|---:|---:|")
    for r in rows:
        lines.append(f"| {r['model']} | {r['condition']} | {r['scoped']} | {r['neutral']} | {r['delta']:+.2f} |")
    lines.append("")
    lines.append(f"**Mean delta on `base` conditions:** {base_mean:+.2f}")
    lines.append(f"**Mean delta on `rag` conditions:** {rag_mean:+.2f}")
    lines.append("")
    lines.append("Note: FT and FT+RAG conditions are unaffected by this ablation because")
    lines.append("the ft_inference service has its own (separate) SYSTEM_PROMPT constant.")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(OUT_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
