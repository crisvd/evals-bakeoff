# Configuration

| Setting | Where | Default | Effect |
|---------|-------|---------|--------|
| `--train`, `--test` | CLI | `data/train.csv`, `data/test.csv` | Datasets (CSV `id,text,intent`, optional `family`, `noisy`, `template`) |
| `--out` | CLI | `runs/` | Where run files are written (git-ignored; `baselines/` holds the committed reference runs) |
| `--prices` | CLI | `config/prices.json` | Price table. **The `llm` entry is a placeholder**; local systems cost 0 in API fees |
| `--max-drop` | `gate` | `0.03` | Largest accuracy drop (fraction) allowed even if not statistically significant |
| `SOPORTE_PATH` | env | `../agente-soporte-hitl` | Checkout providing the rules system |
| `OLLAMA_HOST`, `OLLAMA_MODEL` | env | `http://localhost:11434`, `llama3.2` | Local LLM arm |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | env | none, `gemini-2.0-flash` | Gemini arm. Free tier: **test data only** (text goes to a third party) |
| `EVALKIT_SEMANTIC=1` | env | off | Enables the embeddings test (downloads ~220 MB, needs ~0.5 GB RAM) |

Constants in code you may want to change: `ALPHA = 0.05` (`compare.py`), bootstrap `n_boot = 2000` and `seed = 0` (`stats.py`; results are deterministic for a given seed), the LLM prompt (`systems.PROMPT`), `approx_tokens` (4 characters per token: replace with the provider's count for billing-grade cost), TF-IDF/LogReg hyperparameters (`C=10`, n-gram ranges; fixed before the first run, never tuned on the test set).

Dataset generator: `tools/make_dataset.py` (`SEED`, template pools, noise share). Any change must be followed by regenerating `data/` and **re-creating `baselines/`** (a dataset change makes old baselines incomparable on purpose: the SHA-256 differs and the gate fails).
