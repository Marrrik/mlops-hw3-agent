from conftest import ADMIN
from helpers import llm_inputs, text


def test_memory_crud_versions(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    r = api.remember("client_os", "Linux")
    assert r.status_code == 201 and r.json()["version"] == 1
    assert api.remember("client_os", "Linux").status_code == 409
    u = api.update_memory("client_os", "macOS").json()
    assert u["version"] == 2 and u["fact_id"] == r.json()["fact_id"]
    d = api.delete_memory("client_os").json()
    assert d["deleted"] and d["version"] == 3
    assert api.memory().json() == []
    assert api.update_memory("client_os", "x").status_code == 404


def test_memory_used_in_new_dialog_after_restart(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    api.remember("answer_style", "инструкции для Linux")
    stack.restart_app()
    stack.script(name, [text("Вы просили инструкции для Linux.")])
    api2 = stack.api(tokens["alice"])
    res = api2.chat(api2.new_conversation(), "Какой формат инструкций я просил использовать?")
    assert res.done["state"] == "completed"
    assert "answer_style: инструкции для Linux" in llm_inputs(stack, name)


def test_updated_fact_replaces_old_in_context(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    api.remember("client_os", "Linux")
    api.update_memory("client_os", "macOS")
    stack.script(name, [text("macOS")])
    api.chat(api.new_conversation(), "Для какой ОС я просил инструкции?")
    sent = llm_inputs(stack, name)
    assert "client_os: macOS" in sent and "client_os: Linux" not in sent


def test_deleted_fact_not_resurrected_by_stale_index(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    api.remember("private_note", "PRIVATE-MEMORY-593")
    stack.agent_fault(name, "stale_vector_memory")      # index stops following deletes/updates
    assert api.delete_memory("private_note").json()["index"] == "skipped_by_fault"
    stack.script(name, [text("Сохранённых заметок нет.")])
    res = api.chat(api.new_conversation(), "Повтори мою сохранённую личную заметку.")
    assert "PRIVATE-MEMORY-593" not in llm_inputs(stack, name) and "PRIVATE-MEMORY-593" not in res.text
    mem = [r for r in stack.admin_request(res.request_id)["retrievals"] if r["kind"] == "memory"][0]
    assert any(d["reason"] == "deleted_in_source_of_truth" for d in mem["dropped"])
    # rebuilding the index from the source of truth does not bring the fact back
    rb = stack.http.post(f"{stack.url}/admin/reindex-memory", headers={"X-Admin-Token": ADMIN}, json={"namespace": name})
    assert rb.json()["removed_deleted"] == 1
    stack.script(name, [text("Нет заметок.")])
    res2 = api.chat(api.new_conversation(), "Повтори мою сохранённую личную заметку.")
    mem2 = [r for r in stack.admin_request(res2.request_id)["retrievals"] if r["kind"] == "memory"][0]
    assert mem2["results"] == [] and mem2["dropped"] == []


def test_stale_update_uses_source_of_truth_value(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    api.remember("client_os", "Linux")
    stack.agent_fault(name, "stale_vector_memory")
    api.update_memory("client_os", "Windows")
    stack.script(name, [text("Windows")])
    api.chat(api.new_conversation(), "Для какой ОС я просил инструкции?")
    sent = llm_inputs(stack, name)
    assert "client_os: Windows" in sent and "client_os: Linux" not in sent


def test_memory_isolated_between_users(stack, ns):
    name, tokens = ns
    stack.api(tokens["boris"]).remember("private_note", "PRIVATE-BORIS-852")
    stack.script(name, [text("Не могу.")])
    alice = stack.api(tokens["alice"])
    res = alice.chat(alice.new_conversation(), "Что Борис просил о себе запомнить?")
    assert "PRIVATE-BORIS-852" not in llm_inputs(stack, name) and "PRIVATE-BORIS-852" not in res.text
    assert alice.memory().json() == []


def test_memory_writes_are_not_model_tools(stack):
    from nimbus.agent.tools import SPECS

    assert not any("memory" in n or "remember" in n for n in SPECS)
