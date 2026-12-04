"""Builds data/external.csv from the 44 hand-written tickets of agente-soporte-hitl.

These rows were written by a person for a different purpose and are NEVER used for training here: they answer
"does it still work on wording I did not generate?". Only 44 rows, so every interval is wide, and the rules arm was
developed against exactly these tickets, so its score here is optimistic by construction.
"""
import csv
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
src = Path(os.environ.get("SOPORTE_PATH", root.parent / "agente-soporte-hitl")) / "data" / "tickets_eval.csv"
rows = list(csv.DictReader(src.open(encoding="utf-8")))
with (root / "data" / "external.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "text", "intent", "family", "noisy"], lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({"id": r["id"], "text": r["body"], "intent": r["expected_intent"], "family": "external", "noisy": 0})
print(f"wrote data/external.csv ({len(rows)} rows)")
