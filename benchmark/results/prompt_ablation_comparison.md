# Generation-guardrail prompt ablation

Judge model: **phi3**. Higher score = better. Delta = neutral minus scoped.
Scoped prompt: "Expert on EU VAT (ViDA) regulations. Concise, factual answers."
Neutral prompt: "Answer the question."

| Model | Condition | Scoped | Neutral | Delta |
|---|---|---:|---:|---:|
| phi3 | base | 3.8 | 4.0 | +0.20 |
| phi3 | rag | 4.0 | 4.4 | +0.40 |
| llama3 | base | 3.7 | 4.2 | +0.50 |
| llama3 | rag | 3.9 | 4.1 | +0.20 |
| gemma2 | base | 4.3 | 3.7 | -0.60 |
| gemma2 | rag | 4.0 | 4.1 | +0.10 |

**Mean delta on `base` conditions:** +0.03
**Mean delta on `rag` conditions:** +0.23

Note: FT and FT+RAG conditions are unaffected by this ablation because
the ft_inference service has its own (separate) SYSTEM_PROMPT constant.