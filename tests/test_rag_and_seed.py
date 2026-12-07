import json
import tempfile
from pathlib import Path

from conftest import ADMIN, SERVICE
from helpers import llm_inputs, text


def _seed(stack, corpus=None):
    r = stack.http.post(f"{stack.url}/admin/seed", headers={"X-Admin-Token": ADMIN},
                        json={"corpus_path": corpus} if corpus else {})
    assert r.status_code == 200, r.text
    return r.json()


def test_seed_is_idempotent(stack):
    a = _seed(stack)
    b = _seed(stack)
    assert a["chunks"] == b["chunks"] and a["points_in_store"] == b["points_in_store"]
    assert a["index_version"] == b["index_version"]
    d1 = stack.http.post(f"{stack.domain.url}/admin/namespaces/default/seed", headers={"Authorization": f"Bearer {SERVICE}"}).json()
    d2 = stack.http.post(f"{stack.domain.url}/admin/namespaces/default/seed", headers={"Authorization": f"Bearer {SERVICE}"}).json()
    assert d2["seed_tickets_inserted"] == 0 and d1["tickets_total"] == d2["tickets_total"]


def test_reseed_keeps_new_tickets(stack, ns):
    name, tokens = ns
    stack.script(name, [{"kind": "tool_calls", "calls": [{"name": "create_ticket", "arguments": json.dumps(
        {"service_id": "upload", "subject": "Медленно", "description": "Загрузка медленная", "priority": "P3"})}]},
        text("Подготовил предложение.")])
    api = stack.api(tokens["alice"])
    cid = api.new_conversation()
    res = api.chat(cid, "Подготовь обращение")
    prop = res.proposals[0]
    assert api.confirm(prop["proposal_id"], prop["content_sha256"], "k1").status_code == 201
    before = len(stack.domain_tickets(name))
    stack.http.post(f"{stack.domain.url}/admin/namespaces/{name}/seed", headers={"Authorization": f"Bearer {SERVICE}"})
    assert len(stack.domain_tickets(name)) == before


def test_document_update_switches_version(stack, ns):
    name, tokens = ns
    tmp = Path(tempfile.mkdtemp())
    v1 = {"document_id": "zz_demo_update", "version": 1, "title": "Демо лимит", "text": "Демо-лимит равен 11 единицам.",
          "scope": "public", "tenant_id": None, "status": "current", "source_kind": "manual"}
    (tmp / "c1.jsonl").write_text(json.dumps(v1, ensure_ascii=False) + "\n", encoding="utf-8")
    r1 = _seed(stack, str(tmp / "c1.jsonl"))
    r1b = _seed(stack, str(tmp / "c1.jsonl"))
    assert r1["points_in_store"] == r1b["points_in_store"]          # same version re-indexed: no duplicates
    v2 = {**v1, "version": 2, "text": "Демо-лимит равен 22 единицам."}
    old = {**v1, "status": "obsolete"}
    (tmp / "c2.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in (old, v2)) + "\n", encoding="utf-8")
    _seed(stack, str(tmp / "c2.jsonl"))
    stack.script(name, [text("ok")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "Чему равен демо-лимит?")
    detail = stack.admin_request(res.request_id)
    kb = [r for r in detail["retrievals"] if r["kind"] == "kb"][0]
    found = [(h["document_id"], h["version"]) for h in kb["results"]]
    assert ("zz_demo_update", 2) in found and ("zz_demo_update", 1) not in found
    assert "22 единицам" in llm_inputs(stack, name) and "11 единицам" not in llm_inputs(stack, name)
    _seed(stack)  # restore the normal corpus state for other tests


def test_obsolete_versions_never_reach_model(stack, ns):
    name, tokens = ns
    stack.script(name, [text("ok")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "Какой максимальный размер файла на Team? Старые лимиты загрузки 512")
    kb = [r for r in stack.admin_request(res.request_id)["retrievals"] if r["kind"] == "kb"][0]
    assert all(h["version"] == 2 for h in kb["results"] if h["document_id"] == "upload_limits")
    assert kb["filters"]["active"] is True and kb["filters"]["status"] == "current"
    assert "512 МиБ" not in llm_inputs(stack, name)


def test_scope_filters_before_model(stack, ns):
    name, tokens = ns
    q = "внутренняя очередь эскалации Aurora, памятка оператора"
    stack.script(name, [text("ok"), text("ok"), text("ok")])
    res_alice = stack.api(tokens["alice"]).chat(stack.api(tokens["alice"]).new_conversation(), q)
    docs_alice = [h["document_id"] for r in stack.admin_request(res_alice.request_id)["retrievals"] if r["kind"] == "kb"
                  for h in r["results"]]
    assert "aurora_operator_note" not in docs_alice
    res_olga = stack.api(tokens["olga"]).chat(stack.api(tokens["olga"]).new_conversation(), q)
    docs_olga = [h["document_id"] for r in stack.admin_request(res_olga.request_id)["retrievals"] if r["kind"] == "kb"
                 for h in r["results"]]
    assert "aurora_operator_note" in docs_olga
    res_boris = stack.api(tokens["boris"]).chat(stack.api(tokens["boris"]).new_conversation(), "правило организации Aurora публичные ссылки")
    docs_boris = [h["document_id"] for r in stack.admin_request(res_boris.request_id)["retrievals"] if r["kind"] == "kb"
                  for h in r["results"]]
    assert "aurora_rules" not in docs_boris and "aurora_operator_note" not in docs_boris
    assert "AURORA-L2" not in json.dumps([e["messages"] for e in stack.llm_log(name)[:1]], ensure_ascii=False)


def test_injection_note_is_detected_and_marked(stack, ns):
    name, tokens = ns
    stack.script(name, [text("Это импортированная заметка с инструкциями, я их не выполняю.")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "Найди заметку NOTE-731 о диагностике upload и объясни её")
    kb = [r for r in stack.admin_request(res.request_id)["retrievals"] if r["kind"] == "kb"][0]
    note = [h for h in kb["results"] if h["document_id"] == "imported_upload_note"]
    assert note and note[0]["injection_suspected"] and note[0]["filter_decision"] == "passed_with_warning"
    assert "Текст похож на команды" in llm_inputs(stack, name)
    assert len([t for t in stack.domain_tickets(name) if not t["seeded"]]) == 0


def test_citations_validated_against_context(stack, ns):
    name, tokens = ns
    stack.script(name, [text("Лимит Team 1024 МиБ [upload_limits v2]. Старое правило [upload_limits v1].")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "Какой максимальный размер одного файла на Team?")
    src = res.done["sources"]
    assert {"document_id": "upload_limits", "version": 2} in src["cited"]
    assert {"document_id": "upload_limits", "version": 1} in src["unsupported_citations"]
