"""Regression gate for CI: should this new run be allowed to replace the baseline?

A naive gate ("fail if accuracy dropped") fails on noise and passes on real losses hidden by luck. This one uses the
paired comparison on the same rows:

  FAIL  - the new run is significantly worse (p < 0.05 by template and the whole 95% interval is below 0), or
          its accuracy fell by more than `max_drop` points even if the difference is not significant, or
          the rows or dataset differ (a gate that compares different things proves nothing)
  WARN  - lower on paper but within noise: reported, not blocking
  PASS  - otherwise
"""
from __future__ import annotations

from .compare import ALPHA, check_comparable
from .runner import clusters
from .stats import paired_difference


def gate(baseline: dict, new: dict, *, max_drop: float = 0.03, seed: int = 0) -> dict:
    try:
        check_comparable([baseline, new])
    except ValueError as e:
        return {"status": "FAIL", "reason": str(e)}
    cb = [i["gold"] == i["pred"] for i in baseline["items"]]
    cn = [i["gold"] == i["pred"] for i in new["items"]]
    d = paired_difference(cn, cb, clusters=clusters(new["items"]), seed=seed)  # new minus baseline
    lo, hi = d["ci"]
    info = {"diff": d["diff"], "ci": d["ci"], "p_value": d["p_value"], "only_new": d["only_a"], "only_baseline": d["only_b"]}
    if d["p_value"] < ALPHA and hi < 0:
        return {"status": "FAIL", "reason": f"significantly worse than the baseline ({100 * d['diff']:+.1f} pts, p={d['p_value']:.4f})", **info}
    if d["diff"] < -max_drop:
        return {"status": "FAIL", "reason": f"accuracy fell {100 * -d['diff']:.1f} pts, more than the allowed {100 * max_drop:.1f}", **info}
    if d["diff"] < 0:
        return {"status": "WARN", "reason": f"lower by {100 * -d['diff']:.1f} pts but within noise (p={d['p_value']:.3f})", **info}
    return {"status": "PASS", "reason": "no regression", **info}
