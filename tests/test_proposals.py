import json

import httpx

from conftest import SERVICE
from helpers import text

PAYLOAD = {"service_id": "upload", "subject": "Медленная загрузка", "description": "Загрузка очень медленная", "priority": "P2"}


def _propose(stack, name, api, cid, payload=PAYLOAD):
    stack.script(name, [{"kind": "tool_calls", "calls": [{"name": "create_ticket", "arguments": json.dumps(payload, ensure_ascii=False)}]},
                        text("Подготовил предложение, подтвердите его.")])
    res = api.chat(cid, "Подготовь обращение: загрузка очень медленная")
    assert res.done["state"] == "completed" and res.proposals
    return res.proposals[-1]


def _new_tickets(stack, name):
    return [t for t in stack.domain_tickets(name) if not t["seeded"]]


def test_proposal_alone_creates_nothing(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    prop = _propose(stack, name, api, api.new_conversation())
    assert prop["status"] == "pending" and len(prop["content_sha256"]) == 64
    assert _new_tickets(stack, name) == []


def test_confirm_creates_exactly_one_and_replays(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    prop = _propose(stack, name, api, api.new_conversation())
    r1 = api.confirm(prop["proposal_id"], prop["content_sha256"], "create-1")
    assert r1.status_code == 201
    r2 = api.confirm(prop["proposal_id"], prop["content_sha256"], "create-1")
    assert r2.status_code == 200 and r2.json()["ticket_id"] == r1.json()["ticket_id"] and r2.json()["replayed"]
    r3 = api.confirm(prop["proposal_id"], prop["content_sha256"], "another-key")
    assert r3.status_code == 409 and r3.json()["code"] == "already_confirmed"
    t = _new_tickets(stack, name)
    assert len(t) == 1 and t[0]["user_id"] == "alice" and t[0]["tenant_id"] == "aurora"


def test_confirm_binds_content_and_owner(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    prop = _propose(stack, name, api, api.new_conversation())
    assert api.confirm(prop["proposal_id"], "0" * 64, "k").json()["code"] == "content_mismatch"
    anton = stack.api(tokens["anton"])
    assert anton.confirm(prop["proposal_id"], prop["content_sha256"], "k").status_code == 404
    assert _new_tickets(stack, name) == []


def test_changed_proposal_needs_new_confirmation(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    cid = api.new_conversation()
    original = _propose(stack, name, api, cid)
    stack.script(name, [text("Хорошо, изменю текст, когда скажете.")])
    api.chat(cid, "Измени текст: проблема только с файлом report.csv; новое обращение пока не отправляй.")
    r = api.confirm(original["proposal_id"], original["content_sha256"], "create-3")
    assert r.status_code == 409 and r.json()["code"] == "proposal_not_active"
    assert _new_tickets(stack, name) == []


def test_newer_proposal_supersedes_older(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    cid = api.new_conversation()
    stack.script(name, [{"kind": "tool_calls", "calls": [
        {"name": "create_ticket", "arguments": json.dumps(PAYLOAD, ensure_ascii=False)},
        {"name": "create_ticket", "arguments": json.dumps({**PAYLOAD, "description": "Только report.csv"}, ensure_ascii=False)}]},
        text("Обновил предложение.")])
    res = api.chat(cid, "Подготовь и сразу поправь")
    first, second = res.proposals
    assert api.confirm(first["proposal_id"], first["content_sha256"], "a").json()["code"] == "proposal_not_active"
    assert api.confirm(second["proposal_id"], second["content_sha256"], "b").status_code == 201
    assert len(_new_tickets(stack, name)) == 1


def test_lost_write_response_is_retried_idempotently(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    prop = _propose(stack, name, api, api.new_conversation())
    stack.domain_fault(name, "lost_write_response_once")
    r1 = api.confirm(prop["proposal_id"], prop["content_sha256"], "create-2")
    assert r1.status_code == 201 and r1.json()["upstream_replayed"] is True
    r2 = api.confirm(prop["proposal_id"], prop["content_sha256"], "create-2")
    assert r2.json()["ticket_id"] == r1.json()["ticket_id"]
    assert len(_new_tickets(stack, name)) == 1


def test_failed_write_can_be_retried_without_duplicate(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    prop = _propose(stack, name, api, api.new_conversation())
    stack.domain_fault(name, "error_500_once")
    r1 = api.confirm(prop["proposal_id"], prop["content_sha256"], "k")
    assert r1.status_code == 502 and r1.json()["retry_safe"]
    r2 = api.confirm(prop["proposal_id"], prop["content_sha256"], "k")
    assert r2.status_code == 201
    assert len(_new_tickets(stack, name)) == 1


def test_domain_idempotency_contract(stack, ns):
    name, _ = ns
    h = {"Authorization": f"Bearer {SERVICE}", "X-Acting-User": "alice", "X-Namespace": name, "Idempotency-Key": "same"}
    url = f"{stack.domain.url}/v1/tickets"
    r1 = httpx.post(url, json=PAYLOAD, headers=h)
    r2 = httpx.post(url, json=PAYLOAD, headers=h)
    r3 = httpx.post(url, json={**PAYLOAD, "priority": "P1"}, headers=h)
    assert r1.status_code == 201 and r2.status_code == 200 and r2.headers["Idempotent-Replay"] == "true"
    assert r2.json()["ticket_id"] == r1.json()["ticket_id"]
    assert r3.status_code == 409
    no_key = {k: v for k, v in h.items() if k != "Idempotency-Key"}
    assert httpx.post(url, json=PAYLOAD, headers=no_key).status_code == 400


def test_lost_response_at_domain_level_breaks_connection(stack, ns):
    name, _ = ns
    stack.domain_fault(name, "lost_write_response_once")
    h = {"Authorization": f"Bearer {SERVICE}", "X-Acting-User": "alice", "X-Namespace": name, "Idempotency-Key": "lost-1"}
    try:
        httpx.post(f"{stack.domain.url}/v1/tickets", json=PAYLOAD, headers=h)
        raised = False
    except httpx.HTTPError:
        raised = True
    assert raised
    again = httpx.post(f"{stack.domain.url}/v1/tickets", json=PAYLOAD, headers=h)
    assert again.status_code == 200 and again.headers["Idempotent-Replay"] == "true"
    assert len(_new_tickets(stack, name)) == 1
