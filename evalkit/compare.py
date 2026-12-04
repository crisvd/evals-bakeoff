"""Turning runs into a comparison that says only what the data supports."""
from __future__ import annotations

import json
from pathlib import Path

from .stats import (accuracy, bootstrap_ci, macro_f1, minimum_detectable_difference, paired_difference, percentile,
                    wilson_interval)

DEFAULT_PRICES = Path(__file__).resolve().parent.parent / "config" / "prices.json"
ALPHA = 0.05


def load_prices(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or DEFAULT_PRICES).read_text(encoding="utf-8"))


def price_for(run: dict, prices: dict) -> tuple[float, float]:
    """USD per 1M input / output tokens for this system; local systems cost nothing in API fees."""
    entry = prices["systems"].get(run["system"]) or prices["systems"].get(run["kind"]) or {"in_per_1m": 0.0, "out_per_1m": 0.0}
    return entry["in_per_1m"], entry["out_per_1m"]


def summarise(run: dict, prices: dict | None = None, seed: int = 0) -> dict:
    items = run["items"]
    pairs = [(i["gold"], i["pred"]) for i in items]
    ok = sum(g == p for g, p in pairs)
    lat = sorted(i["latency_ms"] for i in items)
    out = {"system": run["system"], "kind": run["kind"], "n": len(items), "correct": ok,
           "accuracy": ok / len(items), "accuracy_ci": wilson_interval(ok, len(items)),
           "macro_f1": macro_f1(pairs), "macro_f1_ci": bootstrap_ci(macro_f1, pairs, seed=seed),
           "errors": sum(1 for i in items if i["error"]),
           "latency_ms_p50": percentile(lat, 50), "latency_ms_p95": percentile(lat, 95), "slices": {}}
    for field, values in (("family", ("keyword", "paraphrase", "novel")), ("noisy", (0, 1))):
        for v in values:
            sub = [i for i in items if i.get(field) == v]
            if sub:
                k = sum(i["gold"] == i["pred"] for i in sub)
                label = v if field == "family" else ("noisy" if v else "clean")
                out["slices"][label] = {"n": len(sub), "accuracy": k / len(sub), "ci": wilson_interval(k, len(sub))}
    if prices is not None:
        pin, pout = price_for(run, prices)
        tin = sum(i["tokens_in"] for i in items) / len(items)
        tout = sum(i["tokens_out"] for i in items) / len(items)
        out["usd_per_1k_requests"] = 1000 * (tin * pin + tout * pout) / 1e6
    return out


def check_comparable(runs: list[dict]) -> None:
    if len({r["dataset"]["sha256"] for r in runs}) != 1:
        raise ValueError("runs were scored on different datasets (sha256 differs): refusing to compare them")
    ids = [tuple(i["id"] for i in r["items"]) for r in runs]
    if len(set(ids)) != 1:
        raise ValueError("runs do not contain the same rows in the same order")


def compare(runs: list[dict], prices: dict | None = None, seed: int = 0) -> dict:
    check_comparable(runs)
    summaries = [summarise(r, prices, seed) for r in runs]
    correct = {r["system"]: [i["gold"] == i["pred"] for i in r["items"]] for r in runs}
    pairs = []
    names = [r["system"] for r in runs]
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            d = paired_difference(correct[names[a]], correct[names[b]], seed=seed)
            lo, hi = d["ci"]
            if d["p_value"] < ALPHA and lo > 0:
                verdict = f"{names[a]} is better"
            elif d["p_value"] < ALPHA and hi < 0:
                verdict = f"{names[b]} is better"
            else:
                verdict = "no evidence of a difference"
            pairs.append({"a": names[a], "b": names[b], **d, "verdict": verdict,
                          "min_detectable": minimum_detectable_difference(d["n"], (d["only_a"] + d["only_b"]) / d["n"] or 1 / d["n"])})
    return {"dataset": runs[0]["dataset"], "summaries": summaries, "pairs": pairs, "pareto": pareto(summaries)}


def pareto(summaries: list[dict]) -> list[str]:
    """Systems that no other system beats on accuracy, cost and p95 latency at once (cost/latency ties count as equal)."""
    def key(s):
        return (s["accuracy"], -s.get("usd_per_1k_requests", 0.0), -s["latency_ms_p95"])
    front = []
    summaries = [s for s in summaries if s["kind"] != "baseline"]  # a floor is a reference, not a candidate
    for s in summaries:
        dominated = any(all(x >= y for x, y in zip(key(o), key(s))) and key(o) != key(s) for o in summaries if o is not s)
        if not dominated:
            front.append(s["system"])
    return front


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_markdown(result: dict, title: str = "Bake-off") -> str:
    ds = result["dataset"]
    lines = [f"# {title}", "", f"Dataset: `{ds['name'] or 'unnamed'}`, {ds['n']} rows, sha256 `{ds['sha256'][:12]}`. "
             "Intervals are 95%: Wilson for accuracy, bootstrap for macro-F1.", "",
             "| System | Accuracy (95% CI) | Macro-F1 (95% CI) | Errors | p50 ms | p95 ms | USD / 1k requests |",
             "|--------|------------------:|------------------:|-------:|-------:|-------:|------------------:|"]
    for s in result["summaries"]:
        cost = s.get("usd_per_1k_requests")
        lines.append(f"| {s['system']} | {pct(s['accuracy'])} ({pct(s['accuracy_ci'][0])} to {pct(s['accuracy_ci'][1])}) | "
                     f"{pct(s['macro_f1'])} ({pct(s['macro_f1_ci'][0])} to {pct(s['macro_f1_ci'][1])}) | {s['errors']} | "
                     f"{s['latency_ms_p50']:.1f} | {s['latency_ms_p95']:.1f} | {'n/a' if cost is None else f'{cost:.4f}'} |")
    slice_names = [n for n in ("keyword", "paraphrase", "novel", "clean", "noisy") if any(n in s["slices"] for s in result["summaries"])]
    lines += ["", "## Accuracy by slice", "", "| System | " + " | ".join(slice_names) + " |", "|---|" + "---:|" * len(slice_names)]
    for s in result["summaries"]:
        cells = []
        for n in slice_names:
            sl = s["slices"].get(n)
            cells.append("-" if not sl else f"{pct(sl['accuracy'])} (n={sl['n']})")
        lines.append(f"| {s['system']} | " + " | ".join(cells) + " |")
    lines += ["", "## Is the difference real? (paired, same rows)", "",
              "| A | B | A minus B (95% CI) | Only A right | Only B right | McNemar p | Verdict |", "|---|---|---:|---:|---:|---:|---|"]
    for p in result["pairs"]:
        lines.append(f"| {p['a']} | {p['b']} | {100 * p['diff']:+.1f} pts ({100 * p['ci'][0]:+.1f} to {100 * p['ci'][1]:+.1f}) | "
                     f"{p['only_a']} | {p['only_b']} | {p['p_value']:.4f} | {p['verdict']} |")
    lines += ["", f"Not dominated on accuracy, cost and p95 latency together: **{', '.join(result['pareto'])}**."]
    return "\n".join(lines) + "\n"
