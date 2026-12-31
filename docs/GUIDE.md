# Using the harness for your own systems

## 1. Add a system

Implement four members and register it in `evalkit/systems.py`:

```python
class MySystem:
    name, kind = "mine", "classical-ml"      # kind: rules | classical-ml | embeddings | llm | baseline
    def fit(self, rows): ...                  # rows are dicts: id, text, intent (train rows); may do nothing
    def predict(self, text): ...              # return a label string
    def usage(self, text): return (0, 0)      # (input tokens, output tokens); 0 for local systems
```

Add `"mine": MySystem` to `REGISTRY`, and a price entry in `config/prices.json` if it has API costs. Then `python -m evalkit run mine`.

## 2. Use your own data

CSV with columns `id,text,intent` (optional `family`, `noisy` for slices, and `template`: any label shared by rows that are **not independent**, such as the sentence template or the customer they came from; without it every row counts as independent evidence). Pass `--train` and `--test`. Keep three rules:
1. **Train and test must not share texts** (and ideally not templates or customers).
2. **Do not tune on the test set.** Tune on a validation split, then look at the test set once.
3. Keep a **small external set** written by someone else, even if tiny, and report it separately.

## 3. Decide the test-set size first

`minimum_detectable_difference(n, discordant_rate)` gives the smallest gap the test can resolve (80% power). With 360 independent rows and systems that disagree on 15% of rows it is about 6 points; with 44 rows about 16 points. Rows that share a template count for less: pass `design_effect` (4.8 for the closest pair of this bake-off, which disagrees on 20% of rows, so its 360 rows resolve only ~14 points). Adding rows from the same templates barely helps; adding templates does. If the gap you care about is smaller than that, collect more data before comparing.

## 4. Read a comparison

Look in this order: (1) the interval, not the point; (2) the slice table, to see where each system fails; (3) the paired table: a winner is named only with p < 0.05 and an interval excluding zero; (4) cost, latency and errors; (5) the frontier.

## 5. Use the gate in CI

```bash
python -m evalkit bakeoff --systems rules tfidf
python -m evalkit gate baselines/tfidf.json runs/tfidf.json --max-drop 0.03
```

Exit code 1 on `FAIL`. To accept a new level on purpose, copy the new run into `baselines/` in the same commit and say why.

## 6. Report the LLM arm

`python -m evalkit run llm-ollama` (local, free; set `OLLAMA_MODEL`) or `llm-gemini` (free tier; **test data only**: the text is sent to a third party). Replace the `llm` price in `config/prices.json` with your provider's current price first; the shipped value is a placeholder.
