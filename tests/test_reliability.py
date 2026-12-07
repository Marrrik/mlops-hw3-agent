import threading
import time

import httpx

from helpers import llm_inputs, text, tool


def _req(stack, rid):
    return stack.admin_request(rid)["request"]


def test_llm_429_is_retried_with_backoff(stack, ns):
    name, tokens = ns
    stack.script(name, [{"kind": "error", "status": 429, "retry_after": 0.2}, text("Ответ после повтора.")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "привет")
    assert res.done["state"] == "completed" and res.done["llm_retries"] == 1
    calls = stack.admin_request(res.request_id)["llm_calls"]
    assert [c["status"] for c in calls] == ["error", "ok"] and calls[0]["error"].startswith("rate_limited")


def test_llm_5xx_exhausts_retries_and_fails_cleanly(stack, ns):
    name, tokens = ns
    stack.script(name, [{"kind": "error", "status": 500}] * 3)
    api = stack.api(tokens["alice"])
    cid = api.new_conversation()
    res = api.chat(cid, "привет")
    assert res.error["state"] == "failed" and res.error["reason"] == "llm_provider_5xx"
    assert res.error["llm_calls"] == 3
    assert api.messages(cid).json()["messages"] == []      # nothing in history


def test_first_token_timeout_then_retry(stack, ns):
    name, tokens = ns
    stack.script(name, [{"kind": "hang", "seconds": 4}, text("Теперь ответ.")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "привет")
    assert res.done["state"] == "completed" and res.done["llm_retries"] == 1
    assert stack.admin_request(res.request_id)["llm_calls"][0]["error"].startswith("first_token_timeout")


def test_broken_stream_is_not_glued_and_retry_is_new_attempt(stack, ns):
    name, tokens = ns
    stack.script(name, [{"kind": "partial_drop", "text": "Начало ответа, кото", "chunk": 5}])
    api = stack.api(tokens["alice"])
    cid = api.new_conversation()
    res = api.chat(cid, "вопрос", idem="msg-1")
    assert res.error["state"] == "failed" and res.error["partial_discarded"] is True
    first = _req(stack, res.request_id)
    assert first["partial_text"].startswith("Начало") and first["final_text"] is None
    assert api.messages(cid).json()["messages"] == []
    stack.script(name, [text("Полный новый ответ.")])
    res2 = api.chat(cid, "вопрос", idem="msg-1")
    second = _req(stack, res2.request_id)
    assert res2.done["state"] == "completed" and second["attempt"] == 2 and second["retry_of"] == res.request_id
    assert res2.text == "Полный новый ответ."                 # no leftover of the broken generation
    replay = api.chat(cid, "вопрос", idem="msg-1")
    assert replay.events[0]["data"].get("replayed") and replay.text == "Полный новый ответ."
    assert len(stack.llm_log(name)) == 2                      # replay did not call the model
    conflict = api.chat(cid, "другой вопрос", idem="msg-1")
    assert conflict.status_code == 409


def test_step_limit_ends_request_with_state(stack, ns):
    name, tokens = ns
    stack.script(name, [tool("get_ticket", {"ticket_id": f"T10{i}"}) for i in range(6)])
    api = stack.api(tokens["alice"])
    cid = api.new_conversation()
    res = api.chat(cid, "проверь всё")
    assert res.error["state"] == "limited" and res.error["reason"] == "max_llm_calls"
    assert api.messages(cid).json()["messages"] == []


def test_repeated_identical_calls_are_blocked(stack, ns):
    name, tokens = ns
    stack.script(name, [tool("get_account")] * 4)
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "тариф")
    assert res.error["state"] == "limited" and res.error["reason"] == "repeated_tool_calls"
    statuses = [r["status"] for r in stack.admin_request(res.request_id)["tool_calls"]]
    assert statuses == ["ok", "blocked", "blocked"]


def test_vector_store_unavailable_degrades_gracefully(stack, ns):
    name, tokens = ns
    stack.agent_fault(name, "vector_unavailable")
    stack.script(name, [text("Поиск по базе знаний сейчас недоступен.")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "Какой лимит файла на Team?")
    assert res.done["state"] == "completed"
    det = stack.admin_request(res.request_id)
    assert {r["kind"]: r["status"] for r in det["retrievals"]} == {"memory": "unavailable", "kb": "unavailable"}
    assert 'status=\\"unavailable\\"' in llm_inputs(stack, name)


def test_http_tool_error_is_reported_to_model(stack, ns):
    name, tokens = ns
    stack.domain_fault(name, "error_500_once")
    stack.script(name, [tool("get_account"), text("Сервис данных недоступен, попробуйте позже.")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "тариф?")
    row = stack.admin_request(res.request_id)["tool_calls"][0]
    assert row["status"] == "error" and res.done["state"] == "completed"


def test_client_disconnect_cancels_agent_and_llm(stack, ns):
    name, tokens = ns
    stack.script(name, [text("x" * 200, chunk=5, delay_s=0.1)])
    api = stack.api(tokens["alice"])
    cid = api.new_conversation()
    res = api.chat(cid, "длинный ответ", stop_after_events=6)   # meta, statuses, a few deltas, then go away
    deadline = time.time() + 10
    state = None
    while time.time() < deadline:
        state = _req(stack, res.request_id)["state"]
        if state != "running":
            break
        time.sleep(0.2)
    assert state == "cancelled"
    time.sleep(0.5)
    assert stack.llm_log(name)[-1]["aborted"] is True          # the upstream stream was closed too
    assert api.messages(cid).json()["messages"] == []


def test_same_conversation_parallel_request_conflicts(stack, ns):
    name, tokens = ns
    stack.script(name, [text("y" * 60, chunk=3, delay_s=0.1), text("параллельный ответ")])
    api = stack.api(tokens["alice"])
    cid, other = api.new_conversation(), api.new_conversation()
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("first", api.chat(cid, "первый")))
    t.start()
    time.sleep(0.6)
    second = api.chat(cid, "второй")
    parallel = api.chat(other, "в другом диалоге")
    t.join()
    assert second.status_code == 409 and second.http_error["code"] == "conversation_busy"
    assert parallel.done["state"] == "completed"
    assert out["first"].done["state"] == "completed"


def test_ttft_counts_text_not_service_events(stack, ns):
    name, tokens = ns
    stack.script(name, [tool("get_account"), text("Тариф Team.", delay_s=0.4)])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "тариф?")
    first_delta = next(e for e in res.events if e["event"] == "delta")
    service = [e for e in res.events if e["event"] in ("status", "tool_call", "tool_result")]
    assert service and service[0]["t_ms"] < first_delta["t_ms"]
    assert res.done["ttft_ms"] >= 400 and res.done["ttft_ms"] <= res.done["duration_ms"]


def test_request_records_versions_and_usage(stack, ns):
    name, tokens = ns
    stack.script(name, [text("ok")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "привет")
    r = _req(stack, res.request_id)
    assert r["config_version"].startswith("test_mock@") and r["prompt_version"].startswith("system_v1@")
    assert r["tool_schema_version"].startswith("tools-v1@") and r["index_version"]
    assert r["input_tokens"] > 0 and r["cost_estimate"] is not None and r["trace_id"]


def test_message_size_limit(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "а" * 5000)
    assert res.status_code == 413


def test_overload_returns_429(stack, ns):
    name, tokens = ns
    stack.script(name, [text("z" * 40, chunk=2, delay_s=0.15)] * 6)
    api = stack.api(tokens["alice"])
    cids = [api.new_conversation() for _ in range(6)]
    results = []
    threads = [threading.Thread(target=lambda c=c: results.append(api.chat(c, "нагрузка"))) for c in cids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    codes = sorted(r.status_code for r in results)
    assert 429 in codes and 200 in codes
