# Risk matrix

Risks of **the evaluation practice**, which is the thing this repository provides. Scale: L × S (1–5); scores are my judgement.

| # | Risk | L | S | Inherent | Control | Evidence | Residual |
|---|------|--:|--:|---------:|---------|----------|---------:|
| E1 | Choosing a system from noise (small test set, gap inside the interval) | 4 | 4 | 16 | Intervals; paired test; "no evidence of a difference"; minimum detectable difference | `test_says_no_evidence...`, `TestStats` | 4 |
| E1b | Counting correlated rows (same template, same customer) as independent evidence | 4 | 4 | 16 | Interval and paired test by `template`; both p-values shown. It happened here and the published conclusion was corrected | `test_false_alarms_when_rows_share_a_template`, DECISIONS finding 1 | 6 |
| E2 | Optimistic score from data the builder wrote | 4 | 4 | 16 | Novel-wording slice; external set reported separately; the flip is documented | README, DECISIONS finding 2–3 | 6 |
| E3 | Train/test leakage | 3 | 5 | 15 | Disjoint texts and test-only templates, enforced by tests | `test_no_leakage_between_train_and_test` | 3 |
| E4 | Tuning on the test set | 3 | 4 | 12 | Fixed hyperparameters chosen before running; rule written down | DECISIONS | 6 |
| E5 | Comparing runs on different data | 3 | 4 | 12 | SHA-256 per run; compare and gate refuse | `test_refuses_different_datasets_or_rows` | 2 |
| E6 | A flaky gate (blocks on noise) or a blind one (passes real drops) | 3 | 3 | 9 | Paired significance + max drop; WARN tier | `TestGate` | 3 |
| E7 | LLM output treated as trusted (injection, free text) | 3 | 4 | 12 | Strict single-label parse; prompt marks the ticket as data | `TestLLMAdapter` | 3 |
| E8 | Cost numbers read as real quotes | 3 | 3 | 9 | Placeholder price labelled in the file, the report and the docs | `config/prices.json` | 4 |
| E9 | Test data sent to a third party (Gemini arm) | 2 | 4 | 8 | Opt-in; docs say test data only | CONFIGURATION | 3 |
| E10 | Conclusions generalised beyond this data | 4 | 3 | 12 | Limits section; "ranks these systems on this data" | README | 6 |
