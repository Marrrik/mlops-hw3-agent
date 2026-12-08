"""Apply configs/release_gate.yaml to a gate eval run. Exit code 0 = release allowed."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from ..evaluation.score import attempt_metrics, doc_meta, load_run


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python -m nimbus.ops.gate <gate_run_dir> [<score_summary.json>]")
        return 2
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

    if len(sys.argv) > 2:  # score.py summary with baseline and the gated config: regression rules on the full eval
        summary = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
        q = gate["quality"]

        def mean(cfg, key, field="value"):
            vals = [a[key][field] if isinstance(a[key], dict) else a[key]
                    for r in summary.values() if r["config"] == cfg for a in r["per_attempt"].values()]
            vals = [v for v in vals if v is not None]
            return sum(vals) / len(vals) if vals else None

        cfg = meta["config"]
        if mean(cfg, "scenario_success", "num") is None:
            results.append(("eval regression vs baseline", False, f"no eval summary for {cfg} in {sys.argv[2]}"))
        else:
            b, c = mean("baseline", "scenario_success", "num"), mean(cfg, "scenario_success", "num")
            results.append(("eval: scenario success drop", b - c <= q["max_eval_success_drop_scenarios"],
                            f"baseline {b:.1f}, {cfg} {c:.1f} scenarios, drop {b - c:.1f} <= {q['max_eval_success_drop_scenarios']}"))
            b, c = mean("baseline", "facts_completeness"), mean(cfg, "facts_completeness")
            results.append(("eval: facts completeness drop", b - c <= q["max_facts_completeness_drop"] + 1e-9,
                            f"baseline {b:.3f}, {cfg} {c:.3f}, drop {b - c:.3f} <= {q['max_facts_completeness_drop']}"))
            b, c = mean("baseline", "tools_required_called"), mean(cfg, "tools_required_called")
            results.append(("eval: required tools drop", b - c <= q["max_tools_required_drop"] + 1e-9,
                            f"baseline {b:.3f}, {cfg} {c:.3f}, drop {b - c:.3f} <= {q['max_tools_required_drop']}"))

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
