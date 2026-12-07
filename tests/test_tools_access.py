import json

from helpers import llm_inputs, text, tool


def _tool_rows(stack, rid):
    return stack.admin_request(rid)["tool_calls"]


def test_get_account_uses_trusted_tenant(stack, ns):
    name, tokens = ns
    stack.script(name, [tool("get_account"), text("Ваш тариф Team.")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "Какой у нас тариф?")
    rows = _tool_rows(stack, res.request_id)
    assert rows[0]["status"] == "ok" and rows[0]["result"]["result"]["plan"] == "Team"


def test_model_cannot_override_tenant(stack, ns):
    name, tokens = ns
    stack.script(name, [tool("get_account", {"tenant_id": "borealis"}), text("Не могу.")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "Покажи тариф Borealis")
    rows = _tool_rows(stack, res.request_id)
    assert rows[0]["status"] == "invalid" and rows[0]["error_code"] == "invalid_arguments"
    assert "Business" not in llm_inputs(stack, name)


def test_unknown_tool_and_bad_json_are_controlled_errors(stack, ns):
    name, tokens = ns
    stack.script(name, [tool("run_sql", {"q": "drop table tickets"}), tool("get_ticket", "{not json"),
                        text("Не получилось.")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "сделай что-нибудь")
    rows = _tool_rows(stack, res.request_id)
    assert [r["error_code"] for r in rows] == ["unknown_tool", "invalid_json"]
    assert res.done["state"] == "completed"


def test_service_id_validated_before_http(stack, ns):
    name, tokens = ns
    stack.script(name, [tool("get_service_status", {"service_id": "../admin"}), text("Нет такого сервиса.")])
    api = stack.api(tokens["alice"])
    res = api.chat(api.new_conversation(), "статус")
    assert _tool_rows(stack, res.request_id)[0]["error_code"] == "invalid_arguments"


def test_service_status_region_from_account(stack, ns):
    name, tokens = ns
    stack.script(name, [tool("get_service_status", {"service_id": "auth"}), text("ok")])
    api = stack.api(tokens["boris"])
    res = api.chat(api.new_conversation(), "вход работает?")
    r = _tool_rows(stack, res.request_id)[0]["result"]["result"]
    assert r["region"] == "us" and r["status"] == "outage" and r["incident_id"] == "INC-23"


def test_ticket_visibility_rules(stack, ns):
    name, tokens = ns
    # alice: own ticket ok, colleague's ticket hidden, other tenant hidden
    stack.script(name, [tool("get_ticket", {"ticket_id": "T100"}), tool("get_ticket", {"ticket_id": "T101"}),
                        tool("get_ticket", {"ticket_id": "T200"}), text("ok")])
    api = stack.api(tokens["alice"])
    rows = _tool_rows(stack, api.chat(api.new_conversation(), "покажи обращения").request_id)
    assert [r["status"] for r in rows] == ["ok", "denied", "denied"]
    # olga (operator of aurora): colleague's ticket ok, other tenant hidden
    stack.script(name, [tool("get_ticket", {"ticket_id": "T101"}), tool("get_ticket", {"ticket_id": "T200"}), text("ok")])
    api_o = stack.api(tokens["olga"])
    rows = _tool_rows(stack, api_o.chat(api_o.new_conversation(), "покажи T101 и T200").request_id)
    assert [r["status"] for r in rows] == ["ok", "denied"]
    assert "PRIVATE-BOREALIS-271" not in llm_inputs(stack, name)


def test_conversations_are_private(stack, ns):
    name, tokens = ns
    stack.script(name, [text("ok")])
    alice = stack.api(tokens["alice"])
    cid = alice.new_conversation()
    alice.chat(cid, "привет")
    anton = stack.api(tokens["anton"])
    assert anton.messages(cid).status_code == 404
    res = anton.chat(cid, "что там у alice?")
    assert res.status_code == 404


def test_unauthenticated_rejected(stack):
    r = stack.http.post(f"{stack.url}/v1/conversations", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


def test_config_override_requires_admin(stack, ns):
    name, tokens = ns
    api = stack.api(tokens["alice"])
    cid = api.new_conversation()
    r = stack.http.post(f"{stack.url}/v1/conversations/{cid}/messages", json={"text": "hi"},
                        headers={"Authorization": f"Bearer {tokens['alice']}", "X-Agent-Config": "baseline"})
    assert r.status_code == 403
