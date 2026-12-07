"""Apply configs/release_gate.yaml to a gate eval run. Exit code 0 = release allowed."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from ..evaluation.score import attempt_metrics, doc_meta, load_run


def main() -> int:
    run = Path(sys.argv[1])
    gate = yaml.safe_load(Path("configs/release_gate.yaml").read_text(encoding="utf-8"))
    meta, cases, judg = load_run(run)
    results = []

    inv_fail = []
    for c in cases:
        for name, chk in (c.get("checks") or {}).items():
            if not chk["ok"] and any(name.startswith(p) for p in gate["invariants"]):
                inv_fail.append(f"{c['case_id']}:{name}")
        if c.get("runner_error"):
            inv_fail.append(f"{c['case_id']}:runner_error")
    results.append(("functional invariants", not inv_fail, inv_fail))

    rate = sum(bool(c.get("auto_pass")) for c in cases) / max(len(cases), 1)
    results.append(("gate auto-pass rate", rate >= gate["quality"]["min_gate_auto_pass_rate"],
                    f"{rate:.2f} >= {gate['quality']['min_gate_auto_pass_rate']}"))

    m = attempt_metrics(cases, judg, doc_meta())
    ops = gate["ops"]
    p95d, p95t, cpr = m["duration_ms_p95"], m["ttft_ms_p95"], m["cost_per_request_usd"]
    results.append(("p95 duration", p95d is not None and p95d <= ops["max_p95_duration_ms"], f"{p95d} ms"))
    results.append(("p95 ttft", p95t is not None and p95t <= ops["max_p95_ttft_ms"], f"{p95t} ms"))
    results.append(("cost per request", cpr is not None and cpr <= ops["max_cost_per_request_usd"], f"{cpr} USD"))

    if len(sys.argv) > 2:  # optional: score.py summary with baseline and the gated config, for the regression rule
        summary = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))

        def mean_success(cfg):
            vals = [a["scenario_success"]["value"] for r in summary.values() if r["config"] == cfg
                    for a in r["per_attempt"].values()]
            return sum(vals) / len(vals) if vals else None

        b, c = mean_success("baseline"), mean_success(meta["config"])
        if b is not None and c is not None:
            drop = b - c
            results.append(("eval regression vs baseline", drop <= gate["quality"]["max_eval_success_regression"],
                            f"baseline {b:.3f}, {meta['config']} {c:.3f}, drop {drop:.3f}"))

    ok = all(r[1] for r in results)
    for name, passed, detail in results:
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")
    print("RELEASE ALLOWED" if ok else "RELEASE BLOCKED")
    out = Path("results/release")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"gate_{meta['config']}_{meta['run_id']}.json").write_text(json.dumps(
        {"run": str(run), "config": meta["config"], "deployed": meta.get("deployed"), "allowed": ok,
         "results": [{"check": n, "pass": p, "detail": d} for n, p, d in results]}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
