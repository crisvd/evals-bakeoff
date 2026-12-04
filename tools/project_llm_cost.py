"""Projects the API cost of an LLM arm WITHOUT calling any model (no key, no Ollama here).

Tokens are estimated (4 chars per token) and the price is the illustrative placeholder in config/prices.json,
so this is a worked example of the cost column, not a measurement and not a quote.
"""
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from evalkit.compare import load_prices, summarise  # noqa: E402
from evalkit.runner import load_rows, run_system  # noqa: E402
from evalkit.systems import LLM  # noqa: E402

fake = LLM("ollama", post=lambda url, payload: {"message": {"content": "order_status"}})
run = run_system(fake, load_rows(root / "data" / "test.csv"), dataset_name="test.csv")
s = summarise(run, load_prices())
tin = sum(i["tokens_in"] for i in run["items"]) / len(run["items"])
print(f"average estimated tokens per request: {tin:.0f} in, 4 out")
print(f"projected cost at the placeholder price: ${s['usd_per_1k_requests']:.4f} per 1,000 requests "
      f"(${s['usd_per_1k_requests'] * 1000:.2f} per million requests)")
