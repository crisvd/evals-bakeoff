# Bake-off: support-ticket intent

Dataset: `test.csv`, 360 rows, sha256 `89c694993724`. Intervals are 95%: Wilson for accuracy (on the effective number of rows), bootstrap for macro-F1. The 360 rows come from only 83 templates, and rows of one template tend to be right or wrong together, so all the uncertainty below is computed by template, not by row.

| System | Accuracy (95% CI) | Macro-F1 (95% CI) | Errors | p50 ms | p95 ms | USD / 1k requests |
|--------|------------------:|------------------:|-------:|-------:|-------:|------------------:|
| majority | 11.1% (5.7% to 20.6%) | 2.2% (0.9% to 3.6%) | 0 | 0.0 | 0.0 | 0.0000 |
| rules | 36.7% (26.3% to 48.4%) | 37.8% (26.3% to 47.1%) | 0 | 0.0 | 0.1 | 0.0000 |
| tfidf | 83.9% (73.0% to 90.9%) | 83.7% (72.2% to 91.7%) | 0 | 2.2 | 3.3 | 0.0000 |
| embeddings | 91.9% (85.2% to 95.8%) | 92.2% (85.9% to 96.4%) | 0 | 6.9 | 8.7 | 0.0000 |

## Accuracy by slice (95% CI)

| System | keyword (n=126, 33 templates) | paraphrase (n=126, 32 templates) | novel (n=108, 18 templates) | clean (n=238, 67 templates) | noisy (n=122, 62 templates) |
|---|---:|---:|---:|---:|---:|
| majority | 11.1% (3.5% to 30.1%) | 11.1% (4.1% to 26.7%) | 11.1% (3.0% to 33.7%) | 4.6% (1.5% to 13.2%) | 23.8% (12.3% to 41.0%) |
| rules | 66.7% (47.6% to 81.5%) | 19.0% (8.9% to 36.2%) | 22.2% (8.8% to 45.7%) | 33.6% (22.5% to 46.9%) | 42.6% (28.9% to 57.6%) |
| tfidf | 100.0% (89.6% to 100.0%) | 100.0% (89.3% to 100.0%) | 46.3% (26.4% to 67.5%) | 81.9% (69.4% to 90.1%) | 87.7% (74.5% to 94.6%) |
| embeddings | 96.8% (92.1% to 98.8%) | 98.4% (91.6% to 99.7%) | 78.7% (61.3% to 89.6%) | 94.1% (87.4% to 97.4%) | 87.7% (77.1% to 93.8%) |

## Is the difference real? (paired, same rows)

| A | B | A minus B (95% CI) | Only A right | Only B right | p by template | p McNemar (by row) | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| majority | rules | -25.6 pts (-36.4 to -16.4) | 0 | 92 | 0.0000 | 0.0000 | rules is better |
| majority | tfidf | -72.8 pts (-83.1 to -61.7) | 1 | 263 | 0.0000 | 0.0000 | tfidf is better |
| majority | embeddings | -80.8 pts (-89.3 to -71.5) | 4 | 295 | 0.0000 | 0.0000 | embeddings is better |
| rules | tfidf | -47.2 pts (-60.6 to -33.2) | 10 | 180 | 0.0000 | 0.0000 | tfidf is better |
| rules | embeddings | -55.3 pts (-67.2 to -42.7) | 8 | 207 | 0.0000 | 0.0000 | embeddings is better |
| tfidf | embeddings | -8.1 pts (-18.2 to +2.0) | 21 | 50 | 0.1333 | 0.0008 | no evidence of a difference |

The verdict uses the interval and the p-value by template. The McNemar column treats every row as independent; it is shown so the effect of that assumption is visible, not to be used.

### Novel wording only

| A | B | A minus B (95% CI) | Only A right | Only B right | p by template | p McNemar (by row) | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| majority | rules | -11.1 pts (-27.1 to +0.0) | 0 | 12 | 0.5000 | 0.0005 | no evidence of a difference |
| majority | tfidf | -35.2 pts (-57.8 to -14.0) | 1 | 39 | 0.0078 | 0.0000 | tfidf is better |
| majority | embeddings | -67.6 pts (-87.0 to -44.9) | 4 | 77 | 0.0002 | 0.0000 | embeddings is better |
| rules | tfidf | -24.1 pts (-51.3 to +4.8) | 10 | 36 | 0.1387 | 0.0002 | no evidence of a difference |
| rules | embeddings | -56.5 pts (-79.4 to -32.4) | 5 | 66 | 0.0008 | 0.0000 | embeddings is better |
| tfidf | embeddings | -32.4 pts (-61.5 to -2.5) | 15 | 50 | 0.0608 | 0.0000 | no evidence of a difference |

Not dominated on accuracy, cost and p95 latency together: **rules, tfidf, embeddings**.
