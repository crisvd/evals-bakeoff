"""Running a system on a dataset and storing the result as a self-describing JSON file.

A run records, per row: gold label, prediction, latency, token counts and any error. It also records the dataset's
SHA-256, so two runs can only be compared when they were scored on exactly the same rows.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

ERROR_LABEL = "__error__"


class System(Protocol):
    name: str
    kind: str  # rules | classical-ml | embeddings | llm | baseline

    def fit(self, rows: list[dict]) -> None: ...
    def predict(self, text: str) -> str: ...
    def usage(self, text: str) -> tuple[int, int]: ...  # (input tokens, output tokens); 0 for local systems


def load_rows(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


def dataset_hash(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(f"{r['id']}\x1f{r['text']}\x1f{r['intent']}\x1e".encode("utf-8"))
    return h.hexdigest()


def run_system(system, test_rows: list[dict], *, train_rows: list[dict] | None = None, dataset_name: str = "") -> dict:
    t0 = time.perf_counter()
    system.fit(train_rows or [])
    fit_s = time.perf_counter() - t0
    items = []
    for r in test_rows:
        start = time.perf_counter()
        err = None
        try:
            pred = system.predict(r["text"])
        except Exception as e:  # a failing system is a measured result, not a crashed evaluation
            pred, err = ERROR_LABEL, f"{type(e).__name__}: {e}"[:200]
        ms = (time.perf_counter() - start) * 1000
        tin, tout = system.usage(r["text"])
        items.append({"id": r["id"], "gold": r["intent"], "pred": pred, "latency_ms": round(ms, 3),
                      "tokens_in": tin, "tokens_out": tout, "error": err,
                      "family": r.get("family", ""), "template": r.get("template", ""), "noisy": int(r.get("noisy") or 0)})
    return {"schema": 1, "system": system.name, "kind": system.kind,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dataset": {"name": dataset_name, "n": len(test_rows), "sha256": dataset_hash(test_rows)},
            "fit_seconds": round(fit_s, 3), "items": items}


def clusters(items: list[dict]) -> list[str]:
    """One label per row: rows written from the same template are not independent. A row without one stands alone."""
    return [i.get("template") or f"row:{i['id']}" for i in items]


def save_run(run: dict, directory: str | Path) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    # A model tag such as llama3.2:1b or org/model is not a file name (on Windows the colon silently writes a hidden stream)
    path = d / (re.sub(r"[^\w.-]", "_", run["system"]) + ".json")
    path.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return path


def load_run(path: str | Path) -> dict:
    run = json.loads(Path(path).read_text(encoding="utf-8"))
    if run.get("schema") != 1:
        raise ValueError(f"{path}: unsupported run schema {run.get('schema')!r}")
    return run
