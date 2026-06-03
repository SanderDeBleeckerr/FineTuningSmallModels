# Cosine-distance threshold ablation (RQ2)

Judge model: **phi3**. Higher score = better. Delta = no-filter (tau=1.0) minus filter (tau=0.5).

| Model | Condition | tau=0.5 (filter) | tau=1.0 (no filter) | Delta |
|---|---|---:|---:|---:|
| phi3 | rag | 4.0 | 4.2 | +0.20 |
| phi3 | ft_rag | 4.1 | 4.2 | +0.10 |
| llama3 | rag | 3.9 | 4.1 | +0.20 |
| llama3 | ft_rag | 4.3 | 4.0 | -0.30 |
| gemma2 | rag | 4.0 | 4.2 | +0.20 |
| gemma2 | ft_rag | 4.0 | 4.0 | +0.00 |

**Mean delta on `rag` conditions:** +0.20
**Mean delta on `ft_rag` conditions:** -0.07

Caveats: N=10 questions per cell, Ollama generation is stochastic (no temperature pinning),
and the judge (phi3) is also one of the candidate models — results are indicative, not significant.