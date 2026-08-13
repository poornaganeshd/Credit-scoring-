#!/usr/bin/env python3
"""Print the headline numbers from a run report.

Used to keep docs/results.md honest: every figure quoted there should be
reproducible by running this against artifacts/reports/run_report.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(path: Path) -> int:
    if not path.exists():
        print(f"no run report at {path}; run `creditscore train` first", file=sys.stderr)
        return 1
    report = json.loads(path.read_text())

    print("=" * 78)
    print(f"run {report['run_id']}  ·  {report['created_at']}")
    print(f"config {report['config_fingerprint'][:16]}  ·  source {report['data_source']}")
    print("=" * 78)

    print("\nTable 1 — model comparison (test fold)")
    print(f"  {'model':<44} {'AUC':>7} {'KS':>7} {'Gini':>7} {'Brier':>8}")
    for name, payload in report["model_metrics"].items():
        t = payload["test"]
        print(
            f"  {name:<44} {t['roc_auc']:>7.4f} {t['ks_statistic']:>7.4f} "
            f"{t['gini']:>7.4f} {t['brier_score']:>8.5f}"
        )
    print(f"  champion: {report['champion']}")

    print("\nTable 2 — fairness audit (test fold)")
    print(f"  {'dimension':<18} {'DI before':>10} {'DI after':>10} {'EO before':>10} {'EO after':>10}")
    for dimension, before in report["fairness_before"].items():
        after = report["fairness_after"].get(dimension)
        di_a = f"{after['disparate_impact']:.4f}" if after else "—"
        eo_a = f"{after['equalized_odds_difference']:.4f}" if after else "—"
        print(
            f"  {dimension:<18} {before['disparate_impact']:>10.4f} {di_a:>10} "
            f"{before['equalized_odds_difference']:>10.4f} {eo_a:>10}"
        )

    mitigation = report.get("mitigation", {})
    print("\nMitigation ladder")
    print(f"  triggered: {mitigation.get('triggered')}  ·  failed: {mitigation.get('failed_tests')}")
    for stage, payload in (mitigation.get("stages") or {}).items():
        print(
            f"  {stage:<20} AUC {payload['validation_auc_before']:.4f} -> "
            f"{payload['validation_auc_after']:.4f}  resolved={payload['resolved']}  "
            f"DI={payload['disparate_impact']}"
        )
    if mitigation.get("proxy_features_identified"):
        print(f"  proxies: {mitigation['proxy_features_identified']}")
    print(f"  accepted stage: {mitigation.get('accepted_stage')}")
    if mitigation.get("reason"):
        print(f"  note: {mitigation['reason']}")

    pre = (report.get("global_importance_unmitigated") or {}).get("ranking")
    if pre:
        print("\nGlobal SHAP ranking — before mitigation")
        for entry in pre[:6]:
            print(f"  {entry['rank']:>2}. {entry['label']:<34} {entry['mean_abs_shap']:.5f}")

    print("\nGlobal SHAP ranking")
    for entry in (report.get("global_importance") or {}).get("ranking", [])[:10]:
        print(f"  {entry['rank']:>2}. {entry['label']:<34} {entry['mean_abs_shap']:.5f}")

    lift = report.get("lift_table") or []
    if lift:
        print("\nRisk bands")
        for row in (lift[0], lift[-1]):
            print(
                f"  band {int(row['band']):>2}  default {row['default_rate']:.2%}  "
                f"lift {row['lift']:.2f}x  capture {row['cumulative_capture']:.1%}"
            )
    print(f"\nruntime {report['runtime_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("artifacts/reports/run_report.json")
    raise SystemExit(main(target))
