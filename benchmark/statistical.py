import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).parent
RES = ROOT / "results"
FIXED = RES / "scores_fixed.json"             # tau=0.5, scoped prompt (main / baseline)
NOFILTER = RES / "scores_nofilter.json"       # tau=1.0 (cosine ablation)
NEUTRAL = RES / "scores_neutralprompt.json"   # neutral prompt (prompt ablation)
OUT_JSON = RES / "significance.json"
OUT_MD = RES / "significance.md"

MODELS = ["phi3", "llama3", "gemma2"]
N_BOOT = 10000
SEED = 12345


def load_scores(path):
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)["summary"]
    return {k: np.asarray(v["scores"], dtype=float) for k, v in summary.items()}


def analyze(after, before, rng):
    d = after - before
    n = len(d)
    mean_delta = float(np.mean(d))

    nonzero = d[d != 0]
    n_pos = int(np.sum(d > 0))
    n_neg = int(np.sum(d < 0))
    n_zero = int(np.sum(d == 0))

    # Exact sign test: under H0, signs are 50/50 among non-zero diffs.
    if len(nonzero) > 0:
        k = max(n_pos, n_neg)
        p_sign = float(stats.binomtest(k, len(nonzero), 0.5).pvalue)
    else:
        p_sign = 1.0

    try:
        p_wilcoxon = float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
    except ValueError:
        p_wilcoxon = float("nan")

    boot = rng.choice(d, size=(N_BOOT, n), replace=True).mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

    ci_excludes_zero = (ci_lo > 0) or (ci_hi < 0)
    verdict = "significant" if ci_excludes_zero else "within noise"

    return {
        "mean_delta": round(mean_delta, 3),
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_zero": n_zero,
        "p_sign": round(p_sign, 4),
        "p_wilcoxon": (round(p_wilcoxon, 4) if p_wilcoxon == p_wilcoxon else None),
        "ci95": [round(float(ci_lo), 3), round(float(ci_hi), 3)],
        "verdict": verdict,
    }


def main():
    rng = np.random.default_rng(SEED)
    fixed = load_scores(FIXED)
    nofilter = load_scores(NOFILTER)
    neutral = load_scores(NEUTRAL)

    blocks = []

    main_rows = []
    for m in MODELS:
        base = fixed[f"{m}_base"]
        for cond, label in [("rag", "RAG-base"), ("ft", "FT-base"), ("ft_rag", "FT+RAG-base")]:
            r = analyze(fixed[f"{m}_{cond}"], base, rng)
            r.update({"model": m, "gain": label})
            main_rows.append(r)
    blocks.append(("Main benchmark - gains over base (scores_fixed.json)",
                   ["model", "gain"], main_rows))

    cos_rows = []
    for m in MODELS:
        for cond in ["rag", "ft_rag"]:
            r = analyze(nofilter[f"{m}_{cond}"], fixed[f"{m}_{cond}"], rng)
            r.update({"model": m, "condition": cond})
            cos_rows.append(r)
    blocks.append(("Cosine-threshold ablation - delta = tau1.0 - tau0.5 (nofilter - fixed)",
                   ["model", "condition"], cos_rows))

    prompt_rows = []
    for m in MODELS:
        for cond in ["base", "rag"]:
            r = analyze(neutral[f"{m}_{cond}"], fixed[f"{m}_{cond}"], rng)
            r.update({"model": m, "condition": cond})
            prompt_rows.append(r)
    blocks.append(("System-prompt ablation - delta = neutral - scoped (neutralprompt - fixed)",
                   ["model", "condition"], prompt_rows))

    out = {
        "judge_model": "phi3",
        "n_questions": 10,
        "n_bootstrap": N_BOOT,
        "seed": SEED,
        "method": ("Paired per-question diffs; primary test = exact sign test on "
                   "non-zero diffs; secondary = Wilcoxon signed-rank; bootstrap "
                   "95% percentile CI on the mean delta. Verdict 'significant' iff "
                   "the 95% CI excludes 0."),
        "blocks": [{"title": t, "rows": rows} for (t, _, rows) in blocks],
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    lines = ["# Significance analysis", "",
             f"Judge: phi3 | N = 10 paired questions | bootstrap = {N_BOOT} (seed {SEED})", "",
             "Primary test: exact sign test on non-zero diffs. "
             "Secondary: Wilcoxon signed-rank. CI: bootstrap 95% percentile on mean delta. "
             "**Verdict = significant iff 95% CI excludes 0.**", ""]
    for title, keycols, rows in blocks:
        lines.append(f"## {title}")
        lines.append("")
        header = keycols + ["mean delta", "95% CI", "p_sign", "p_wilcoxon",
                            "+/-/0", "verdict"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")
        for r in rows:
            keys = [str(r[c]) for c in keycols]
            ci = f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
            pw = "n/a" if r["p_wilcoxon"] is None else f"{r['p_wilcoxon']:.3f}"
            counts = f"{r['n_pos']}/{r['n_neg']}/{r['n_zero']}"
            verdict = "**significant**" if r["verdict"] == "significant" else "within noise"
            lines.append("| " + " | ".join(keys + [
                f"{r['mean_delta']:+.2f}", ci, f"{r['p_sign']:.3f}", pw, counts, verdict
            ]) + " |")
        lines.append("")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
