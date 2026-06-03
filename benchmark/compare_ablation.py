import json
from pathlib import Path

ROOT = Path(__file__).parent
BASELINE = ROOT / "results" / "scores_fixed.json"        # tau=0.5
NOFILTER = ROOT / "results" / "scores_nofilter.json"     # tau=1.0
OUT_JSON = ROOT / "results" / "ablation_comparison.json"
OUT_MD = ROOT / "results" / "ablation_comparison.md"

CONDITIONS = ["rag", "ft_rag"]
MODELS = ["phi3", "llama3", "gemma2"]


def main():
    with open(BASELINE, encoding="utf-8") as f:
        base_data = json.load(f)
        base = base_data["summary"]
    with open(NOFILTER, encoding="utf-8") as f:
        nofilt = json.load(f)["summary"]
    judge_model = base_data.get("judge_model", "unknown")

    rows = []
    for m in MODELS:
        for c in CONDITIONS:
            key = f"{m}_{c}"
            b = base.get(key, {}).get("mean")
            n = nofilt.get(key, {}).get("mean")
            delta = None if (b is None or n is None) else round(n - b, 2)
            rows.append({"model": m, "condition": c, "tau_0.5": b, "tau_1.0": n, "delta": delta})

    rag_deltas = [r["delta"] for r in rows if r["condition"] == "rag" and r["delta"] is not None]
    ftrag_deltas = [r["delta"] for r in rows if r["condition"] == "ft_rag" and r["delta"] is not None]
    rag_mean = round(sum(rag_deltas) / len(rag_deltas), 2) if rag_deltas else None
    ftrag_mean = round(sum(ftrag_deltas) / len(ftrag_deltas), 2) if ftrag_deltas else None

    out = {
        "description": "Retrieval-stage guardrail ablation: tau=0.5 (filter) vs tau=1.0 (no filter).",
        "judge_model": judge_model,
        "rows": rows,
        "mean_delta_rag": rag_mean,
        "mean_delta_ft_rag": ftrag_mean,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = []
    lines.append("# Cosine-distance threshold ablation (RQ2)")
    lines.append("")
    lines.append("Judge model: **phi3**. Higher score = better. Delta = no-filter (tau=1.0) minus filter (tau=0.5).")
    lines.append("")
    lines.append("| Model | Condition | tau=0.5 (filter) | tau=1.0 (no filter) | Delta |")
    lines.append("|---|---|---:|---:|---:|")
    for r in rows:
        lines.append(f"| {r['model']} | {r['condition']} | {r['tau_0.5']} | {r['tau_1.0']} | {r['delta']:+.2f} |")
    lines.append("")
    lines.append(f"**Mean delta on `rag` conditions:** {rag_mean:+.2f}")
    lines.append(f"**Mean delta on `ft_rag` conditions:** {ftrag_mean:+.2f}")
    lines.append("")
    lines.append("Caveats: N=10 questions per cell, Ollama generation is stochastic (no temperature pinning),")
    lines.append("and the judge (phi3) is also one of the candidate models — results are indicative, not significant.")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    print(OUT_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
