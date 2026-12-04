# Bake-off: support-ticket intent

Dataset: `test.csv`, 360 rows, sha256 `89c694993724`. Intervals are 95%: Wilson for accuracy, bootstrap for macro-F1.

| System | Accuracy (95% CI) | Macro-F1 (95% CI) | Errors | p50 ms | p95 ms | USD / 1k requests |
|--------|------------------:|------------------:|-------:|-------:|-------:|------------------:|
| majority | 11.1% (8.3% to 14.8%) | 2.2% (1.7% to 2.8%) | 0 | 0.0 | 0.0 | 0.0000 |
| rules | 36.7% (31.9% to 41.8%) | 37.8% (33.0% to 42.0%) | 0 | 0.1 | 0.1 | 0.0000 |
| tfidf | 83.9% (79.7% to 87.3%) | 83.7% (79.6% to 87.2%) | 0 | 1.5 | 1.6 | 0.0000 |
| embeddings | 91.9% (88.7% to 94.3%) | 92.2% (89.2% to 94.7%) | 0 | 6.9 | 8.9 | 0.0000 |

## Accuracy by slice

| System | keyword | paraphrase | novel | clean | noisy |
|---|---:|---:|---:|---:|---:|
| majority | 11.1% (n=126) | 11.1% (n=126) | 11.1% (n=108) | 4.6% (n=238) | 23.8% (n=122) |
| rules | 66.7% (n=126) | 19.0% (n=126) | 22.2% (n=108) | 33.6% (n=238) | 42.6% (n=122) |
| tfidf | 100.0% (n=126) | 100.0% (n=126) | 46.3% (n=108) | 81.9% (n=238) | 87.7% (n=122) |
| embeddings | 96.8% (n=126) | 98.4% (n=126) | 78.7% (n=108) | 94.1% (n=238) | 87.7% (n=122) |

## Is the difference real? (paired, same rows)

| A | B | A minus B (95% CI) | Only A right | Only B right | McNemar p | Verdict |
|---|---|---:|---:|---:|---:|---|
| majority | rules | -25.6 pts (-30.0 to -21.1) | 0 | 92 | 0.0000 | rules is better |
| majority | tfidf | -72.8 pts (-77.5 to -68.1) | 1 | 263 | 0.0000 | tfidf is better |
| majority | embeddings | -80.8 pts (-84.7 to -76.4) | 4 | 295 | 0.0000 | embeddings is better |
| rules | tfidf | -47.2 pts (-52.8 to -41.7) | 10 | 180 | 0.0000 | tfidf is better |
| rules | embeddings | -55.3 pts (-60.6 to -50.0) | 8 | 207 | 0.0000 | embeddings is better |
| tfidf | embeddings | -8.1 pts (-12.5 to -3.6) | 21 | 50 | 0.0008 | embeddings is better |

Not dominated on accuracy, cost and p95 latency together: **rules, tfidf, embeddings**.
