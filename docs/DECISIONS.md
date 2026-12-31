# Decisions, method and findings

## The question and the decision rule

*Which classifier should route a support ticket?* The rule for naming a winner was written before looking at results: **a system is "better" only if the paired 95% interval of the difference excludes zero and the exact paired test gives p < 0.05; otherwise the report says "no evidence of a difference".** The rule has not changed since; the way its two ingredients are computed was corrected later, from by row to by template (finding 1). Cost and latency are reported next to accuracy, and a system is on the final frontier only if no other candidate beats it on accuracy, cost and p95 latency together (the majority baseline is a floor, not a candidate).

## The dataset

`tools/make_dataset.py` (seeded, checked by a test) generates Spanish tickets for 9 intents from three template families per intent:

| Family | What it contains | In train? |
|--------|------------------|-----------|
| keyword | The vocabulary a keyword system expects ("reembolso", "abogado") | yes |
| paraphrase | The same intent in other words | yes |
| **novel** | Phrasings that appear **only in the test set** | **no** |

About 20% of the rows drawn get noise (no accents, typos, upper/lower case), recorded in `noisy`; exact repeats are then discarded and clean rows repeat more often, so the final share is 24% of train and 34% of test. The column `template` names the sentence each row was made from: 72 in train, 83 in test, 18 of them novel. Train 432 rows, test 360 (126 keyword, 126 paraphrase, 108 novel). No text appears in both (a test enforces it). The 44 hand-written tickets of agente-soporte-hitl are a separate **external** set, never used for training.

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

1. **Embeddings vs TF-IDF: no evidence of a difference, after correcting my own analysis.** Embeddings score higher (79% vs 46% on the novel slice; overall +8.1 points) but, by template, the overall interval is -2.0 to +18.2 (p = 0.13) and the novel one +2.5 to +61.5 (p = 0.06). The first version treated the 360 rows as independent and published 3.6 to 12.5, p = 0.0008. They come from 83 sentences, and the design effect of the difference is 4.8: for this comparison the 360 rows are worth about 75. McNemar has the same problem as the row bootstrap (it assumes independent discordant rows), so the verdict now uses an exact sign test on template totals, which is McNemar when every row stands alone. TF-IDF is perfect on wording it has seen.
2. **The ranking flips on the external set.** Rules 100% (but developed on those very tickets), tfidf 75%, embeddings 70.5%; tfidf vs embeddings is *no evidence of a difference* (p = 0.69), and 44 rows resolve only gaps above ~16 points. Choosing from one dataset would have been wrong in one direction or the other.
3. **The rules arm scores 37% on this synthetic set**, while scoring 100% on the set it was built for. That gap is the cost of hand-tuned keywords meeting new wording, and a reminder that a system's score on "its own" data is not evidence.
4. **Paired testing is sharper than comparing intervals.** `test_paired_difference_beats_comparing_two_intervals` builds two systems whose separate intervals overlap but whose paired difference is significant.
5. **Accuracy hides rare classes**: `test_macro_f1_punishes_ignoring_a_rare_class` (95% accuracy, never finds a class, macro-F1 below 0.6). The report shows both.

## Bugs and corrections while building

| What | How it showed up | Fix |
|------|------------------|-----|
| First dataset design overwrote the `family` label with `noisy` | Slices could not show novel-wording accuracy once noise was applied | Two separate columns: `family` and `noisy` |
| The "frontier" listed the majority baseline | Its latency of 0 ms made it "not dominated" | Baselines are excluded from the frontier |
| A test compared a Wilson upper bound to exactly 1.0 | `0.9999999999999999 != 1.0` | Compare approximately |
| The headline "embeddings beat TF-IDF, p = 0.0008" was not supported | A later review noticed that 360 rows from 83 templates are not 360 independent observations | Intervals and tests by template; conclusion corrected everywhere; a simulation test shows the row-level false-alarm rate |
| A model tag such as `llama3.2:1b` was used as a file name | On Windows the colon wrote the run to a hidden stream and left an empty file | The name is sanitised |
| Rules scored 37% and looked like a bug in the harness | Suspicion before accepting the number | Verified by running the same code on its original 44 tickets: 100% (the harness is right; the keywords do not cover the new wording) |

## Design choices

- **Statistics in the standard library.** Wilson, bootstrap, design effect, the exact paired tests and percentile are ~180 lines and are tested against known values and a coverage simulation, so a reader can audit them; scikit-learn and fastembed are used only for the systems under test.
- **A crashing system is a result.** Errors are counted as wrong and reported; an LLM that times out must not abort the comparison or silently disappear.
- **Dataset hash in every run.** A gate that compares different data proves nothing, so it fails.
- **The gate is not "accuracy dropped".** It fails on a significant paired drop (by template) or a drop larger than `max_drop` (default 3 points), warns on noise, and passes otherwise.
- **Model output is data.** The LLM adapter accepts exactly one known label; anything else is an error, never a guess.

## Next steps

Many more templates (or real, varied tickets): the number of distinct sentences, not of rows, is what limits this bake-off. Measure the LLM arm (Ollama, or Gemini free tier with test data only); calibration and abstention (a system that says "I don't know" and routes to a person); cost per correct answer; a larger external set.
