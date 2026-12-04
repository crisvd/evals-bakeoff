# Decisions, method and findings

## The question and the decision rule

*Which classifier should route a support ticket?* The rule for naming a winner was written before looking at results: **a system is "better" only if the paired 95% interval of the difference excludes zero and the exact McNemar test gives p < 0.05; otherwise the report says "no evidence of a difference".** Cost and latency are reported next to accuracy, and a system is on the final frontier only if no other candidate beats it on accuracy, cost and p95 latency together (the majority baseline is a floor, not a candidate).

## The dataset

`tools/make_dataset.py` (seeded, checked by a test) generates Spanish tickets for 9 intents from three template families per intent:

| Family | What it contains | In train? |
|--------|------------------|-----------|
| keyword | The vocabulary a keyword system expects ("reembolso", "abogado") | yes |
| paraphrase | The same intent in other words | yes |
| **novel** | Phrasings that appear **only in the test set** | **no** |

About 20% of rows get noise (no accents, typos, upper/lower case), recorded in `noisy`. Train 432 rows, test 360 (126 keyword, 126 paraphrase, 108 novel). No text appears in both (a test enforces it). The 44 hand-written tickets of agente-soporte-hitl are a separate **external** set, never used for training.

**Known weakness:** a handful of templates per intent with random slots. A learned model can memorise the templates, so its keyword/paraphrase scores (100% for tfidf) are inflated; only the *novel* slice and the external set say anything about unseen wording.

## Systems

| System | What it is | Notes |
|--------|-----------|-------|
| majority | Most common training label | Floor: below it, something is broken |
| rules | `RuleClassifier` of agente-soporte-hitl, imported unchanged | Not retrained or tuned for this data |
| tfidf | Word 1-2-grams + character 3-5-grams, logistic regression (C=10) | scikit-learn, `random_state=0` |
| embeddings | `paraphrase-multilingual-MiniLM-L12-v2` (fastembed, local ONNX) + logistic regression | The same model as rag-hibrido-pgvector |
| llm | Ollama or Gemini, temperature 0 | Adapter and offline tests only; **not measured** (no key or local model available) |

No hyperparameter was tuned on the test set; the two learned systems use fixed settings chosen before the first run.

## Findings (each is reproducible with the commands in the README)

1. **Embeddings beat TF-IDF on unseen wording** (79% vs 46% on the novel slice; overall +8.1 points, paired interval 3.6 to 12.5, p = 0.0008). TF-IDF is perfect on wording it has seen.
2. **The ranking flips on the external set.** Rules 100% (but developed on those very tickets), tfidf 75%, embeddings 70.5%; tfidf vs embeddings is *no evidence of a difference* (p = 0.69), and 44 rows resolve only gaps above ~20 points. Choosing from one dataset would have been wrong in one direction or the other.
3. **The rules arm scores 37% on this synthetic set**, while scoring 100% on the set it was built for. That gap is the cost of hand-tuned keywords meeting new wording, and a reminder that a system's score on "its own" data is not evidence.
4. **Paired testing is sharper than comparing intervals.** `test_paired_difference_beats_comparing_two_intervals` builds two systems whose separate intervals overlap but whose paired difference is significant.
5. **Accuracy hides rare classes**: `test_macro_f1_punishes_ignoring_a_rare_class` (95% accuracy, never finds a class, macro-F1 below 0.6). The report shows both.

## Bugs and corrections while building

| What | How it showed up | Fix |
|------|------------------|-----|
| First dataset design overwrote the `family` label with `noisy` | Slices could not show novel-wording accuracy once noise was applied | Two separate columns: `family` and `noisy` |
| The "frontier" listed the majority baseline | Its latency of 0 ms made it "not dominated" | Baselines are excluded from the frontier |
| A test compared a Wilson upper bound to exactly 1.0 | `0.9999999999999999 != 1.0` | Compare approximately |
| Rules scored 37% and looked like a bug in the harness | Suspicion before accepting the number | Verified by running the same code on its original 44 tickets: 100% (the harness is right; the keywords do not cover the new wording) |

## Design choices

- **Statistics in the standard library.** Wilson, bootstrap, exact McNemar and percentile are ~100 lines and are tested against known values and a coverage simulation, so a reader can audit them; scikit-learn and fastembed are used only for the systems under test.
- **A crashing system is a result.** Errors are counted as wrong and reported; an LLM that times out must not abort the comparison or silently disappear.
- **Dataset hash in every run.** A gate that compares different data proves nothing, so it fails.
- **The gate is not "accuracy dropped".** It fails on a significant paired drop or a drop larger than `max_drop` (default 3 points), warns on noise, and passes otherwise.
- **Model output is data.** The LLM adapter accepts exactly one known label; anything else is an error, never a guess.

## Next steps

Measure the LLM arm (Ollama, or Gemini free tier with test data only); more varied or real (anonymised) data; calibration and abstention (a system that says "I don't know" and routes to a person); cost per correct answer; a larger external set.
