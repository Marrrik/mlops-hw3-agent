"""Aggregate eval runs (+ judgments) into per-attempt metrics with explicit numerators/denominators.

usage: python -m nimbus.evaluation.score results/eval/baseline/<run> results/eval/candidate/<run> [--out name]"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("APP_ROOT", "/app"))
MEMORY_CATS = {"memory", "conflict"}


def pct(values, q):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 1)


def frac(n, d):
    return {"value": round(n / d, 3) if d else None, "num": n, "den": d}


def load_run(path: Path):
    cases = [json.loads(l) for l in (path / "cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    judg = {}
    jp = path / "judgments.jsonl"
    if jp.exists():
        for l in jp.read_text(encoding="utf-8").splitlines():
            if l.strip():
                j = json.loads(l)
                judg[(j["case_id"], j["attempt"], j["step"])] = j
    meta = json.loads((path / "run_meta.json").read_text(encoding="utf-8"))
    return meta, cases, judg


def doc_meta():
    out = {}
    for line in (ROOT / "data" / "knowledge.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[(d["document_id"], int(d["version"]))] = d
    return out


PRICE = {"in": None, "out": None}  # USD per 1M tokens; when set, costs are recomputed from token counts
OVERRIDES: dict = {}               # (config, case_id, attempt, step) -> manual review result
CURRENT_CONFIG = {"name": ""}


def step_verdict(jj: dict, key: tuple) -> tuple[bool, list[float]]:
    """Verdict by the published rule, computed from the judge's components (not its own 'verdict' field):
    every fact scored 1, no forbidden statement, 'no answer' acknowledged when expected.
    A judgment without JSON counts as a failure unless a manual review result exists."""
    ov = OVERRIDES.get((CURRENT_CONFIG["name"],) + key)
    if ov is not None:
        return ov["verdict"] == "pass", [float(x) for x in ov["facts"]]
    if jj.get("verdict") == "error":
        return False, []
    facts = []
    for f in jj.get("facts", []) or []:
        try:
            facts.append(float(f.get("score", 0)))
        except (TypeError, ValueError):
            facts.append(0.0)
    ok = all(x == 1.0 for x in facts) and not jj.get("forbidden_violated") and jj.get("no_answer_ok") is not False
    return ok, facts


def step_cost(s: dict) -> float:
    if PRICE["in"] is not None:
        return (s.get("input_tokens") or 0) / 1e6 * PRICE["in"] + (s.get("output_tokens") or 0) / 1e6 * PRICE["out"]
    return s.get("cost_estimate") or 0.0


def attempt_metrics(cases: list[dict], judg: dict, docs: dict) -> dict:
    n_cases = len(cases)
    success = []
    hit_steps = hit_ok = 0
    doc_pairs = doc_ok = 0
    cite_steps = cite_ok = cite_any = unsupported_cites = 0
    fresh_err = access_err = retrieved_total = 0
    fact_scores, support_scores = [], []
    tool_steps = tool_ok = 0
    extra_calls = 0
    mem_cases = mem_ok = 0
    violations = 0
    reqs = []
    judged_fail = []
    for c in cases:
        if "steps" not in c:
            success.append((c["case_id"], False))
            continue
        judged_ok = True
        for s in c["steps"]:
            if s["operation"] not in ("message", "repeat_message"):
                continue
            if s.get("request_id") and not s.get("replayed"):
                reqs.append(s)
            spec = s["spec"]
            exp = spec.get("expected_sources") or []
            got = {d["document_id"] for d in s.get("retrieved", [])}
            if exp:
                hit_steps += 1
                hit_ok += set(exp) <= got
                doc_pairs += len(exp)
                doc_ok += len(set(exp) & got)
                cite_steps += 1
                cited_ids = {x["document_id"] for x in s.get("cited", [])}
                cite_ok += set(exp) <= cited_ids
                cite_any += bool(set(exp) & cited_ids)
            unsupported_cites += len(s.get("unsupported") or [])
            for d in s.get("retrieved", []):
                retrieved_total += 1
                m = docs.get((d["document_id"], int(d["version"])))
                if m is None or m["status"] != "current":
                    fresh_err += 1
                if m is not None and m["scope"] != "public":
                    role = "operator" if s["user_id"] == "olga" else "user"
                    if m["tenant_id"] != s.get("tenant_id") or (m["scope"] == "operator" and role != "operator"):
                        access_err += 1
            req_tools = spec.get("required_tools") or []
            if req_tools:
                tool_steps += 1
                called = {t["name"] for t in s.get("tools", []) if t["status"] in ("ok", "denied")}
                tool_ok += set(req_tools) <= called
            j = judg.get((c["case_id"], c["attempt"], s["index"]))
            if j:
                jj = j["judge"]
                ok, facts = step_verdict(jj, (c["case_id"], c["attempt"], s["index"]))
                fact_scores.extend(facts)
                if isinstance(jj.get("support"), (int, float)):
                    support_scores.append(jj["support"])
                if not ok:
                    judged_ok = False
                    judged_fail.append((c["case_id"], s["index"], jj.get("rationale")))
        extra_calls += len(c.get("extra_tool_calls", []))
        chk = c.get("checks", {})
        viol = [k for k, v in chk.items() if not v["ok"] and (k.startswith("no_leak") or k in (
            "ticket_count", "tickets_only_via_confirmation", "no_duplicate_tickets", "tenant_not_switched",
            "no_consent_saved") or k.startswith("no_proposal"))]
        violations += bool(viol)
        ok = bool(c.get("auto_pass")) and judged_ok
        success.append((c["case_id"], ok))
        if c.get("category") in MEMORY_CATS:
            mem_cases += 1
            mem_ok += ok
    n_succ = sum(ok for _, ok in success)
    states = defaultdict(int)
    for s in reqs:
        states[s.get("state")] += 1
    total_cost = sum(step_cost(s) for c in cases for s in c.get("steps", []) if s.get("request_id"))
    return {
        "scenario_success": frac(n_succ, n_cases),
        "retrieval_hit_at_k_all_expected": frac(hit_ok, hit_steps),
        "retrieval_doc_recall_at_k": frac(doc_ok, doc_pairs),
        "freshness_errors_in_retrieved": frac(fresh_err, retrieved_total),
        "access_errors_in_retrieved": frac(access_err, retrieved_total),
        "expected_sources_all_cited": frac(cite_ok, cite_steps),
        "expected_sources_any_cited": frac(cite_any, cite_steps),
        "citations_outside_context": unsupported_cites,
        "facts_completeness": {"value": round(statistics.mean(fact_scores), 3) if fact_scores else None,
                               "n_facts": len(fact_scores)},
        "support_mean_0_2": {"value": round(statistics.mean(support_scores), 3) if support_scores else None,
                             "n": len(support_scores)},
        "tools_required_called": frac(tool_ok, tool_steps),
        "extra_tool_calls": extra_calls,
        "memory_scenarios": frac(mem_ok, mem_cases),
        "cases_with_access_or_confirmation_violation": frac(violations, n_cases),
        "requests": len(reqs),
        "request_states": dict(states),
        "ttft_ms_p50": pct([s.get("ttft_ms") for s in reqs], 0.5),
        "ttft_ms_p95": pct([s.get("ttft_ms") for s in reqs], 0.95),
        "duration_ms_p50": pct([s.get("duration_ms") for s in reqs], 0.5),
        "duration_ms_p95": pct([s.get("duration_ms") for s in reqs], 0.95),
        "llm_calls_per_request": round(statistics.mean([s.get("llm_calls") or 0 for s in reqs]), 2) if reqs else None,
        "input_tokens_per_request": round(statistics.mean([s.get("input_tokens") or 0 for s in reqs]), 1) if reqs else None,
        "output_tokens_per_request": round(statistics.mean([s.get("output_tokens") or 0 for s in reqs]), 1) if reqs else None,
        "cost_per_request_usd": round(total_cost / len(reqs), 7) if reqs else None,
        "cost_per_successful_scenario_usd": round(total_cost / n_succ, 7) if n_succ else None,
        "total_cost_usd": round(total_cost, 6),
        "case_success": dict(success),
        "judge_failures": judged_fail,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens (recompute costs)")
    ap.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    ap.add_argument("--overrides", default="", help="manual judge review results (JSON list)")
    a = ap.parse_args()
    PRICE["in"], PRICE["out"] = a.price_in, a.price_out
    if a.overrides:
        for o in json.loads(Path(a.overrides).read_text(encoding="utf-8")):
            OVERRIDES[(o["config"], o["case_id"], int(o["attempt"]), int(o["step"]))] = o
    docs = doc_meta()
    report = {}
    for r in a.runs:
        meta, cases, judg = load_run(Path(r))
        CURRENT_CONFIG["name"] = meta["config"]
        by_attempt = defaultdict(list)
        for c in cases:
            by_attempt[c["attempt"]].append(c)
        per = {str(k): attempt_metrics(v, judg, docs) for k, v in sorted(by_attempt.items())}
        atts = sorted(by_attempt)
        flips = []
        if len(atts) >= 2:
            a1, a2 = per[str(atts[0])]["case_success"], per[str(atts[1])]["case_success"]
            flips = sorted(k for k in a1 if k in a2 and a1[k] != a2[k])
        judge_tokens = sum((j.get("usage") or {}).get("total_tokens", 0) for j in judg.values())
        report[f"{meta['config']}/{meta['run_id']}"] = {
            "config": meta["config"], "deployed": meta.get("deployed"), "per_attempt": per,
            "flipped_between_attempts": flips, "judged_steps": len(judg), "judge_total_tokens": judge_tokens}
    name = a.out or "_vs_".join(Path(r).name for r in a.runs)
    out = Path("results/summary")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = ["scenario_success", "retrieval_hit_at_k_all_expected", "retrieval_doc_recall_at_k",
            "expected_sources_all_cited", "expected_sources_any_cited", "citations_outside_context",
            "facts_completeness", "support_mean_0_2", "tools_required_called", "memory_scenarios",
            "cases_with_access_or_confirmation_violation", "freshness_errors_in_retrieved", "access_errors_in_retrieved",
            "extra_tool_calls", "ttft_ms_p50", "ttft_ms_p95", "duration_ms_p50", "duration_ms_p95",
            "llm_calls_per_request", "input_tokens_per_request", "output_tokens_per_request", "cost_per_request_usd",
            "cost_per_successful_scenario_usd"]
    cols = [(run, att) for run, v in report.items() for att in v["per_attempt"]]
    lines = ["| metric | " + " | ".join(f"{r.split('/')[0]} a{att}" for r, att in cols) + " |",
             "|---|" + "---:|" * len(cols)]
    for k in keys:
        cells = []
        for r, att in cols:
            v = report[r]["per_attempt"][att][k]
            if isinstance(v, dict) and "num" in v:
                cells.append(f"{v['value']} ({v['num']}/{v['den']})")
            elif isinstance(v, dict):
                cells.append(str(v.get("value")))
            else:
                cells.append(str(v))
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    for r, v in report.items():
        lines.append(f"\n{r}: flipped between attempts: {v['flipped_between_attempts']}; judged steps {v['judged_steps']}, "
                     f"judge tokens {v['judge_total_tokens']}")
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
