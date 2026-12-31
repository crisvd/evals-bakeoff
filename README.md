# evals-bakeoff — A reusable evaluation harness that says *how sure we are*, and a bake-off: rules vs TF-IDF vs embeddings (vs LLM)

![CI](https://github.com/crisvd/evals-bakeoff/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Cost](https://img.shields.io/badge/runs%20at-%240-green)

🇪🇸 Resumen en español: [README.es.md](README.es.md)

## The problem

"System A scores 91%, system B scores 89%, ship A" is how many AI projects pick their approach. With 360 independent test rows an accuracy carries about ±3 points of uncertainty, so a 2-point gap is noise; rows made from the same template are not independent, so the real uncertainty is larger still; and a number measured on data written by the same person who built the system is optimistic. This repository is a small harness (`evalkit/`, standard library for the statistics) that makes those mistakes hard to make, plus a worked case: **which classifier should route a support ticket: keyword rules, TF-IDF, embeddings, or an LLM?**

## What the harness does

| Feature | Why it matters |
|---------|----------------|
| **95% confidence intervals** (Wilson for accuracy, bootstrap for macro-F1) | A bare percentage hides the uncertainty |
| **Uncertainty by template, not by row** (cluster bootstrap, design effect, exact sign test on template totals) | Rows written from one template are right or wrong together; counting each as new evidence makes noise look significant (it did here: see below) |
| **Paired comparison on the same rows** (exact test + bootstrap interval of the difference; McNemar when rows are independent) | Much sharper than comparing two separate intervals; names a winner only when the data supports it, otherwise prints *no evidence of a difference* |
| **Slices** (keyword / paraphrase / novel wording / clean / noisy) | The overall number hides *where* a system fails |
| **Cost, latency (p50/p95) and errors** per system | The best model on accuracy is rarely the best choice once cost and speed count; a failing system is a measured result, not a crashed run |
| **Dataset fingerprint** (SHA-256) | Two runs are compared only if they were scored on exactly the same rows |
| **Regression gate for CI** (`PASS` / `WARN` / `FAIL`) | Fails on a *real* drop, warns on noise, refuses to compare different datasets |
| **Minimum detectable difference** | Tells you *before* running whether the test set can resolve the gap you care about |

## The bake-off, measured

Test set: 360 synthetic Spanish tickets, 9 intents ([how it is built](docs/DECISIONS.md#the-dataset)). The 360 rows come from **83 sentence templates** (the 108 *novel wording* rows from only 18), so the 95% intervals are computed by template.

| System | Accuracy | Macro-F1 | Keyword | Paraphrase | **Novel wording** | p95 latency |
|--------|---------:|---------:|--------:|-----------:|------------------:|------------:|
| majority (floor) | 11.1% (5.7 to 20.6) | 2.2% | 11% | 11% | 11% | 0 ms |
| rules (agente-soporte-hitl, unchanged) | 36.7% (26.3 to 48.4) | 37.8% | 67% | 19% | 22% | 0.1 ms |
| tfidf + logistic regression | 83.9% (73.0 to 90.9) | 83.7% | 100% | 100% | **46%** | 3.3 ms |
| embeddings + logistic regression | **91.9%** (85.2 to 95.8) | 92.2% | 97% | 98% | **79%** | 8.7 ms |
| LLM | **not run** (no key and no local model here; see below) | | | | | |

**Embeddings vs TF-IDF: no evidence of a difference.** Embeddings score 8.1 points higher, but the paired 95% interval by template is -2.0 to +18.2 (p = 0.13). On novel wording alone the gap is 32 points, interval 2.5 to 61.5, p = 0.06: suggestive, not established by 18 templates. Both beat the rules by far (47 and 55 points, p < 0.0001).

**I first published the opposite.** The earlier version of this README said "3.6 to 12.5, McNemar p = 0.0008: a real difference". That test assumes independent rows, and these are not: the 71 rows where the two systems disagree come from only 19 templates. The accuracies did not change; the certainty did. The report shows both p-values side by side so the effect of the assumption is visible.

**The same systems on 44 tickets written by a person** (the hand-written set of agente-soporte-hitl, never used for training):

| System | Accuracy (95% CI) |
|--------|------------------:|
| rules | 100% (92.0 to 100.0) |
| tfidf | 75.0% (60.6 to 85.4) |
| embeddings | 70.5% (55.8 to 81.8) |

**The ranking flips.** On the external set the rules win, and tfidf vs embeddings is *no evidence of a difference* (p = 0.69). Why: the rules were developed against exactly those 44 tickets (so 100% is optimistic by construction), while the learned models were trained on synthetic wording. Neither dataset alone gives the answer, and 44 rows can only resolve gaps of about 16 points or more. **What the bake-off teaches is that the data decides, so you measure on data that looks like production before choosing.**

### Reading the numbers honestly

- tfidf's 100% on the keyword and paraphrase slices is **template memorisation** (the generator has few templates per intent). The *novel wording* column is the real generalisation figure: 46% (26 to 68) vs 79% (61 to 90).
- The rules arm is "as shipped in another repository", tuned for different tickets. Its score here says *its keyword lists do not cover this wording*, not "rules are bad": rules remain the right tool where wording is controlled and each decision must be explainable.
- **The LLM arm was not measured**: no API key and no local model on this machine. The adapter is implemented and tested offline (strict output parsing, injection-safe prompt, token and cost accounting). A worked cost projection (`tools/project_llm_cost.py`) shows how the cost column works; its price is a placeholder, not a quote.

## Run it (free, local)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip
python -m evalkit bakeoff                      # -> runs/*.json + reports/bakeoff.md
python -m evalkit --test data/external.csv --out runs_external bakeoff --report reports/external.md
python -m evalkit compare runs/rules.json runs/tfidf.json
python -m evalkit compare baselines/majority.json baselines/rules.json baselines/tfidf.json baselines/embeddings.json --report reports/bakeoff.md   # the committed report
python -m evalkit gate baselines/tfidf.json runs/tfidf.json     # exit code 1 on FAIL
python -m unittest discover -s tests                            # 46 tests (one runs only with EVALKIT_SEMANTIC=1)
```

Python 3.12+ (the pinned scikit-learn 1.9 requires it). The rules arm needs a checkout of [agente-soporte-hitl](https://github.com/crisvd/agente-soporte-hitl) next to this folder (or `SOPORTE_PATH`). The embeddings arm downloads a ~220 MB model once and needs about 0.5 GB of free RAM.

## Tests

Known-value checks of every statistic, a simulation showing the Wilson interval covers the true rate ~95% of the time, paired-vs-unpaired behaviour, a simulation showing that the row-level test raises false alarms when rows share a template and the template-level one does not, the comparison and gate decisions (including *refuses different datasets*), crashing systems, the LLM adapter (strict parsing, injection, usage), dataset reproducibility and **no train/test leakage**, committed baselines, and floors for the real systems.

## Limits

Synthetic data (templated Spanish) with a short intent list; only 83 templates, too few to separate the two learned systems, and a bootstrap over the 18 novel ones is itself approximate; one task; no LLM measurement; a 44-row external set; latencies are single-process on one laptop; the bake-off ranks *these* systems on *this* data, not in general.

## Documentation

[Decisions and findings](docs/DECISIONS.md) · [Using the harness for your own systems](docs/GUIDE.md) · [Configuration](docs/CONFIGURATION.md) · [Risk matrix](docs/risk-matrix.md) · [What companies ask](docs/enterprise-qa.md) · [Reports](reports/) · [How AI was used](AI-USAGE.md)

## License

MIT
