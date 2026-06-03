# Significance analysis

## Main benchmark - gains over base (scores_fixed.json)

| model | gain | mean delta | 95% CI | p_sign | p_wilcoxon | +/-/0 | verdict |
|---|---|---|---|---|---|---|---|
| phi3 | RAG-base | +0.20 | [-0.30, +0.60] | 0.688 | 0.688 | 4/2/4 | within noise |
| phi3 | FT-base | +0.60 | [+0.00, +1.20] | 0.219 | 0.156 | 5/1/4 | within noise |
| phi3 | FT+RAG-base | +0.30 | [-0.30, +0.90] | 0.727 | 0.562 | 5/3/2 | within noise |
| llama3 | RAG-base | +0.20 | [-0.70, +1.10] | 0.688 | 0.781 | 4/2/4 | within noise |
| llama3 | FT-base | +0.20 | [-0.20, +0.60] | 0.625 | 0.625 | 3/1/6 | within noise |
| llama3 | FT+RAG-base | +0.60 | [+0.00, +1.30] | 0.219 | 0.188 | 5/1/4 | within noise |
| gemma2 | RAG-base | -0.30 | [-0.80, +0.20] | 0.453 | 0.453 | 2/5/3 | within noise |
| gemma2 | FT-base | -0.30 | [-1.00, +0.40] | 1.000 | 0.438 | 3/4/3 | within noise |
| gemma2 | FT+RAG-base | -0.30 | [-0.90, +0.20] | 0.688 | 0.531 | 2/4/4 | within noise |

## Cosine-threshold ablation - delta = tau1.0 - tau0.5 (nofilter - fixed)

| model | condition | mean delta | 95% CI | p_sign | p_wilcoxon | +/-/0 | verdict |
|---|---|---|---|---|---|---|---|
| phi3 | rag | +0.20 | [-0.30, +0.80] | 1.000 | 0.750 | 3/2/5 | within noise |
| phi3 | ft_rag | +0.10 | [-0.20, +0.40] | 1.000 | 1.000 | 2/1/7 | within noise |
| llama3 | rag | +0.20 | [-0.50, +1.20] | 1.000 | 1.000 | 2/3/5 | within noise |
| llama3 | ft_rag | -0.30 | [-0.80, +0.20] | 0.453 | 0.453 | 2/5/3 | within noise |
| gemma2 | rag | +0.20 | [-0.20, +0.60] | 0.625 | 0.625 | 3/1/6 | within noise |
| gemma2 | ft_rag | +0.00 | [-1.00, +0.90] | 1.000 | 0.916 | 5/5/0 | within noise |

## System-prompt ablation - delta = neutral - scoped (neutralprompt - fixed)

| model | condition | mean delta | 95% CI | p_sign | p_wilcoxon | +/-/0 | verdict |
|---|---|---|---|---|---|---|---|
| phi3 | base | +0.20 | [-0.70, +0.90] | 0.375 | 0.562 | 4/1/5 | within noise |
| phi3 | rag | +0.40 | [-0.20, +1.00] | 0.453 | 0.359 | 5/2/3 | within noise |
| llama3 | base | +0.50 | [-0.10, +1.20] | 0.375 | 0.312 | 4/1/5 | within noise |
| llama3 | rag | +0.20 | [-0.70, +1.00] | 0.625 | 0.750 | 3/1/6 | within noise |
| gemma2 | base | -0.60 | [-1.20, +0.00] | 0.219 | 0.156 | 1/5/4 | within noise |
| gemma2 | rag | +0.10 | [-0.30, +0.50] | 1.000 | 1.000 | 3/2/5 | within noise |
