"""CLI.

  python -m evalkit run tfidf                       # one system -> runs/tfidf.json
  python -m evalkit bakeoff                          # majority, rules, tfidf, embeddings -> runs/ + reports/bakeoff.md
  python -m evalkit compare runs/rules.json runs/tfidf.json [--report FILE]
  python -m evalkit gate runs/baseline.json runs/new.json [--max-drop 0.03]   # exit 1 on FAIL
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .compare import compare, load_prices, render_markdown
from .gate import gate
from .runner import load_rows, load_run, run_system, save_run
from .systems import make_system

ROOT = Path(__file__).resolve().parent.parent
TITLE = "Bake-off: support-ticket intent"
LOCAL = ["majority", "rules", "tfidf", "embeddings"]


def _run(name: str, train, test, out: Path, dataset_name: str) -> dict:
    run = run_system(make_system(name), test, train_rows=train, dataset_name=dataset_name)
    save_run(run, out)
    return run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evalkit")
    p.add_argument("--train", default=str(ROOT / "data" / "train.csv"))
    p.add_argument("--test", default=str(ROOT / "data" / "test.csv"))
    p.add_argument("--out", default=str(ROOT / "runs"))
    p.add_argument("--prices", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run").add_argument("system")
    b = sub.add_parser("bakeoff")
    b.add_argument("--systems", nargs="*", default=LOCAL)
    b.add_argument("--report", default=str(ROOT / "reports" / "bakeoff.md"))
    c = sub.add_parser("compare")
    c.add_argument("runs", nargs="+")
    c.add_argument("--report", default=None, help="also write the comparison to this file")
    g = sub.add_parser("gate")
    g.add_argument("baseline")
    g.add_argument("new")
    g.add_argument("--max-drop", type=float, default=0.03)
    a = p.parse_args(argv)

    if a.cmd == "gate":
        r = gate(load_run(a.baseline), load_run(a.new), max_drop=a.max_drop)
        print(json.dumps(r, indent=2, default=list))
        return 1 if r["status"] == "FAIL" else 0
    if a.cmd == "compare":
        md = render_markdown(compare([load_run(x) for x in a.runs], load_prices(a.prices)), TITLE)
        if a.report:
            Path(a.report).write_text(md, encoding="utf-8", newline="\n")
        print(md)
        return 0
    train, test = load_rows(a.train), load_rows(a.test)
    name = Path(a.test).name
    if a.cmd == "run":
        run = _run(a.system, train, test, Path(a.out), name)
        print(render_markdown(compare([run], load_prices(a.prices))))
        return 0
    runs = []
    for s in a.systems:
        print(f"running {s} ...", file=sys.stderr)
        runs.append(_run(s, train, test, Path(a.out), name))
    md = render_markdown(compare(runs, load_prices(a.prices)), TITLE)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0
