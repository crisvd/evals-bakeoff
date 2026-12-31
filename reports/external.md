# Bake-off: support-ticket intent

Dataset: `external.csv`, 44 rows, sha256 `3c8dd409c2b7`. Intervals are 95%: Wilson for accuracy, bootstrap for macro-F1. Every row counts as independent.

| System | Accuracy (95% CI) | Macro-F1 (95% CI) | Errors | p50 ms | p95 ms | USD / 1k requests |
|--------|------------------:|------------------:|-------:|-------:|-------:|------------------:|
| majority | 11.4% (5.0% to 24.0%) | 2.3% (0.5% to 4.2%) | 0 | 0.0 | 0.0 | 0.0000 |
| rules | 100.0% (92.0% to 100.0%) | 100.0% (100.0% to 100.0%) | 0 | 0.1 | 0.1 | 0.0000 |
| tfidf | 75.0% (60.6% to 85.4%) | 73.2% (55.7% to 85.1%) | 0 | 2.3 | 2.7 | 0.0000 |
| embeddings | 70.5% (55.8% to 81.8%) | 74.9% (54.6% to 85.5%) | 0 | 5.8 | 7.7 | 0.0000 |

## Accuracy by slice (95% CI)

| System | clean (n=44) |
|---|---:|
| majority | 11.4% (5.0% to 24.0%) |
| rules | 100.0% (92.0% to 100.0%) |
| tfidf | 75.0% (60.6% to 85.4%) |
| embeddings | 70.5% (55.8% to 81.8%) |

## Is the difference real? (paired, same rows)

| A | B | A minus B (95% CI) | Only A right | Only B right | p by template | p McNemar (by row) | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| majority | rules | -88.6 pts (-97.7 to -79.5) | 0 | 39 | 0.0000 | 0.0000 | rules is better |
| majority | tfidf | -63.6 pts (-81.8 to -45.5) | 4 | 32 | 0.0000 | 0.0000 | tfidf is better |
| majority | embeddings | -59.1 pts (-75.0 to -40.9) | 2 | 28 | 0.0000 | 0.0000 | embeddings is better |
| rules | tfidf | +25.0 pts (+13.6 to +38.6) | 11 | 0 | 0.0010 | 0.0010 | rules is better |
| rules | embeddings | +29.5 pts (+15.9 to +43.2) | 13 | 0 | 0.0002 | 0.0002 | rules is better |
| tfidf | embeddings | +4.5 pts (-4.5 to +15.9) | 4 | 2 | 0.6875 | 0.6875 | no evidence of a difference |

Not dominated on accuracy, cost and p95 latency together: **rules**.
