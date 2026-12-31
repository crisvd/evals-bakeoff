# What Companies Ask, Require and Need to Understand

| Question | Answer | Honest gap |
|----------|--------|------------|
| How do we know the model is good enough to launch? | Accuracy with a 95% interval on a held-out set, by slice, plus an external set; a launch bar is written before testing | Synthetic data here; real launches need a sample of real (anonymised) tickets |
| How big must the test set be? | `minimum_detectable_difference` answers it: 360 independent rows resolve gaps of about 6 points, 44 rows only ~16; the 360 rows here come from 83 templates and resolve only ~14 | Depends on how often systems disagree |
| Rules, classic ML, embeddings or an LLM? | Decide with the frontier of accuracy, cost, latency and errors on *your* data. Here both learned systems beat the rules on wording the rules were not written for, the two learned systems cannot be told apart (embeddings score higher, p = 0.13), rules win where wording is controlled, and the ranking flipped between datasets | The LLM arm was not measured (no key or local model) |
| What does it cost per 1,000 requests? | Local systems: no API fee. The LLM projection uses a placeholder price and an estimated token count | Replace with the provider's current price and real token counts |
| How do we stop quality from silently dropping? | A CI gate on paired differences with committed baselines: FAIL on a significant drop, WARN on noise | The baseline is a snapshot of one dataset; drift in production needs monitoring (see the observability project) |
| Can the evaluation be reproduced? | Seeded data generator, fixed hyperparameters, dataset hash in each run, deterministic bootstrap | Embedding model downloads depend on the model hub |
| Is test data sent anywhere? | Not by default. The Gemini arm is opt-in and for test data only | Real customer text must not use it without a contract |
| How do you handle systems that fail or time out? | A failure is scored as wrong and counted separately; the comparison continues | No retry policy: a flaky provider inflates the error column |
| Fairness or bias? | Not assessed: the data has no demographic attributes | A real deployment needs slice analysis by customer segment and language variety |
| Who owns the evaluation? | The team that owns the use case; the harness is code, the data and the launch bar are decisions | |
