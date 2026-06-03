import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


plt.rcParams.update({
    "font.size": 10,
    "font.family": "sans-serif",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "lines.linewidth": 1.5,
    "patch.linewidth": 0.5,
})

sns.set_palette("husl")
COLORS = {
    "base": "#1f77b4",      # blue
    "rag": "#ff7f0e",       # orange
    "ft": "#2ca02c",        # green
    "ft_rag": "#d62728",    # red
}


def load_scores(scores_file: Path) -> dict[str, Any]:
    """Load scores.json"""
    with open(scores_file, encoding="utf-8") as f:
        return json.load(f)


def fig_summary_bars(scores: dict, out_dir: Path) -> None:
    """Bar chart: mean scores by condition and model."""
    summary = scores["summary"]
    conditions = ["base", "rag", "ft", "ft_rag"]
    data = []
    for key, val in summary.items():
        condition = None
        for cond in conditions:
            if key.endswith(f"_{cond}"):
                condition = cond
                model = key[: -len(cond) - 1]
                break
        if condition:
            data.append({"Model": model, "Condition": condition, "Mean Score": val["mean"]})

    df = pd.DataFrame(data)
    pivot = df.pivot(index="Model", columns="Condition", values="Mean Score")
    cols_to_use = [c for c in ["base", "rag", "ft", "ft_rag"] if c in pivot.columns]
    pivot = pivot[cols_to_use]

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(pivot.index))
    width = 0.2

    for i, condition in enumerate(pivot.columns):
        color = COLORS.get(condition, "#888888")
        ax.bar(x + i*width, pivot[condition].values, width, label=condition, color=color)

    ax.set_xlabel("Model")
    ax.set_ylabel("Mean Score (1–5)")
    ax.set_title("Benchmark Results by Condition and Model")
    ax.set_xticks(x + 1.5*width)
    ax.set_xticklabels([m.capitalize() for m in pivot.index])
    ax.legend(title="Condition", loc="lower right")
    ax.set_ylim([0, 5])
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_summary_bars.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved fig_summary_bars.pdf")


def fig_heatmap_per_question(scores: dict, out_dir: Path) -> None:
    """Heatmap: per-question scores for all condition×model combos."""
    per_q = scores["per_question"]
    questions = [q["question_id"] for q in per_q]

    conditions = ["base", "rag", "ft", "ft_rag"]
    matrix = []

    for condition in conditions:
        row = []
        for q in per_q:
            scores_for_condition = [
                s for key, s in q["scores"].items()
                if key.endswith(f"_{condition}")
            ]
            row.append(np.mean(scores_for_condition))
        matrix.append(row)

    matrix = np.array(matrix)

    fig, ax = plt.subplots(figsize=(10, 3))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=1, vmax=5, aspect="auto")

    ax.set_xticks(np.arange(len(questions)))
    ax.set_yticks(np.arange(len(conditions)))
    ax.set_xticklabels(questions)
    ax.set_yticklabels(conditions)
    ax.set_xlabel("Question ID")
    ax.set_ylabel("Condition")
    ax.set_title("Mean Scores by Question and Condition (averaged across models)")

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Score (1–5)")

    for i in range(len(conditions)):
        for j in range(len(questions)):
            text = ax.text(j, i, f"{matrix[i, j]:.1f}",
                          ha="center", va="center", color="black", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_heatmap_questions.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved fig_heatmap_questions.pdf")


def fig_per_model_comparison(scores: dict, out_dir: Path) -> None:
    """Side-by-side box plots for each model across conditions."""
    summary = scores["summary"]

    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    models = ["phi3", "llama3", "gemma2"]
    conditions = ["base", "rag", "ft", "ft_rag"]

    for ax, model in zip(axes, models):
        data_for_plot = []
        labels_for_plot = []

        for condition in conditions:
            key = f"{model}_{condition}"
            scores_list = summary[key]["scores"]
            data_for_plot.append(scores_list)
            labels_for_plot.append(condition)

        bp = ax.boxplot(data_for_plot, labels=labels_for_plot, patch_artist=True)

        for patch, condition in zip(bp["boxes"], conditions):
            patch.set_facecolor(COLORS[condition])
            patch.set_alpha(0.7)

        ax.set_title(f"{model.capitalize()}")
        ax.set_ylabel("Score (1–5)" if ax == axes[0] else "")
        ax.set_ylim([0, 5.5])
        ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("Score Distribution by Condition within Each Model", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_model_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved fig_model_comparison.pdf")


def fig_ft_vs_rag_gain(scores: dict, out_dir: Path) -> None:
    summary = scores["summary"]
    models = ["phi3", "llama3", "gemma2"]

    ft_gains = []
    rag_impacts = []

    for model in models:
        base_score = summary[f"{model}_base"]["mean"]
        ft_score = summary[f"{model}_ft"]["mean"]
        rag_score = summary[f"{model}_rag"]["mean"]

        ft_gains.append(ft_score - base_score)
        rag_impacts.append(rag_score - base_score)

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(models))
    width = 0.35

    bars1 = ax.bar(x - width/2, ft_gains, width, label="Fine-Tuning Gain", color=COLORS["ft"])
    bars2 = ax.bar(x + width/2, rag_impacts, width, label="RAG Impact", color=COLORS["rag"])

    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.8)
    ax.set_ylabel("Score Change vs. Base Model")
    ax.set_title("Fine-Tuning vs. RAG Impact on Performance")
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in models])
    ax.legend()
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f"{height:+.2f}",
                   ha="center", va="bottom" if height >= 0 else "top", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_ft_vs_rag_gain.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved fig_ft_vs_rag_gain.pdf")


def table_summary_stats(scores: dict, out_dir: Path) -> None:
    """Generate LaTeX table with summary statistics."""
    summary = scores["summary"]

    rows = []
    models = ["phi3", "llama3", "gemma2"]
    conditions = ["base", "rag", "ft", "ft_rag"]
    for model in models:
        for condition in conditions:
            key = f"{model}_{condition}"
            if key not in summary:
                continue
            s_list = summary[key]["scores"]
            mean = summary[key]["mean"]
            std = np.std(s_list)
            rows.append({
                "Model": model.capitalize(),
                "Condition": condition,
                "Mean": f"{mean:.2f}",
                "Std": f"{std:.2f}",
                "Min": min(s_list),
                "Max": max(s_list),
            })

    df = pd.DataFrame(rows)

    latex_str = df.to_latex(index=False, escape=False)

    out_file = out_dir / "table_summary.tex"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(latex_str)

    print(f"[OK] Saved table_summary.tex")


def table_gains_summary(scores: dict, out_dir: Path) -> None:
    """Generate LaTeX table with FT and RAG gains."""
    summary = scores["summary"]
    models = ["phi3", "llama3", "gemma2"]

    rows = []
    for model in models:
        base = summary[f"{model}_base"]["mean"]
        rag = summary[f"{model}_rag"]["mean"]
        ft = summary[f"{model}_ft"]["mean"]
        ft_rag = summary[f"{model}_ft_rag"]["mean"]

        rows.append({
            "Model": model.capitalize(),
            "Base": f"{base:.2f}",
            "RAG Δ": f"{rag - base:+.2f}",
            "FT Δ": f"{ft - base:+.2f}",
            "FT+RAG Δ": f"{ft_rag - base:+.2f}",
        })

    df = pd.DataFrame(rows)
    latex_str = df.to_latex(index=False, escape=False)

    out_file = out_dir / "table_gains.tex"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(latex_str)

    print(f"[OK] Saved table_gains.tex")


def generate_html_index(out_dir: Path) -> None:
    html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Benchmark Visualization Results</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 2em; }
        h1 { color: #333; }
        .figure { margin: 2em 0; padding: 1em; border: 1px solid #ccc; }
        .figure img { max-width: 100%; height: auto; }
        .figure figcaption { margin-top: 0.5em; font-style: italic; color: #666; }
        .table { margin: 2em 0; }
        code { background: #f0f0f0; padding: 0.2em 0.5em; }
    </style>
</head>
<body>
    <h1>Benchmark Visualization Results</h1>
    <p>Publication-quality figures and tables generated from <code>scores.json</code>.</p>

    <h2>Figures (PDF)</h2>
    <ul>
        <li><a href="fig_summary_bars.pdf">fig_summary_bars.pdf</a> – Mean scores by condition and model</li>
        <li><a href="fig_model_comparison.pdf">fig_model_comparison.pdf</a> – Box plots per model</li>
        <li><a href="fig_heatmap_questions.pdf">fig_heatmap_questions.pdf</a> – Per-question score heatmap</li>
        <li><a href="fig_ft_vs_rag_gain.pdf">fig_ft_vs_rag_gain.pdf</a> – FT vs RAG impact comparison</li>
    </ul>

    <h2>Tables (LaTeX)</h2>
    <ul>
        <li><code>table_summary.tex</code> – Full summary statistics (mean, std, min, max)</li>
        <li><code>table_gains.tex</code> – FT and RAG gains relative to base model</li>
    </ul>

    <h2>LaTeX Integration</h2>
    <p>To include figures in your LaTeX document:</p>
    <pre>\\begin{figure}[h]
  \\centering
  \\includegraphics[width=0.9\\textwidth]{fig_summary_bars.pdf}
  \\caption{Mean scores by condition and model.}
  \\label{fig:summary}
\\end{figure}</pre>

    <p>To include tables:</p>
    <pre>\\begin{table}[h]
  \\centering
  \\input{table_gains.tex}
  \\caption{Fine-tuning and RAG gains relative to base model.}
  \\label{tab:gains}
\\end{table}</pre>
</body>
</html>
"""

    out_file = out_dir / "index.html"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[OK] Saved index.html")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="benchmark_results.json")
    parser.add_argument("--scores", default="scores.json")
    parser.add_argument("--out", default=".")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    scores = load_scores(Path(args.scores))

    print("\nGenerating publication-quality visualizations...")
    fig_summary_bars(scores, out_dir)
    fig_per_model_comparison(scores, out_dir)
    fig_heatmap_per_question(scores, out_dir)
    fig_ft_vs_rag_gain(scores, out_dir)

    table_summary_stats(scores, out_dir)
    table_gains_summary(scores, out_dir)

    generate_html_index(out_dir)

    print(f"\n[OK] All outputs saved to {out_dir}/")
    print("\nGenerated files:")
    print("  Figures (PDF):")
    print("    - fig_summary_bars.pdf")
    print("    - fig_model_comparison.pdf")
    print("    - fig_heatmap_questions.pdf")
    print("    - fig_ft_vs_rag_gain.pdf")
    print("  Tables (LaTeX):")
    print("    - table_summary.tex")
    print("    - table_gains.tex")
    print("  Documentation:")
    print("    - index.html (LaTeX integration guide)")


if __name__ == "__main__":
    main()
