import json


def tool(name: str, args: dict | str | None = None) -> dict:
    a = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
    return {"kind": "tool_calls", "calls": [{"name": name, "arguments": a}]}


def text(t: str, **kw) -> dict:
    return {"kind": "text", "text": t, **kw}


def llm_inputs(stack, ns: str) -> str:
    """Everything the simulated model received in this namespace, as one string."""
    return json.dumps([e["messages"] for e in stack.llm_log(ns)], ensure_ascii=False)
