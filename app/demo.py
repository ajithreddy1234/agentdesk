"""Scripted model for repeatable interviews. All tools, graph edges and writes are real.

This model only proposes writes for exact fixtures. The graph also routes clear illness reports. This module never reads the evaluation labels.
"""
import json
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

CASES = [
    (13, "Refund all 3 damaged bags of atta in order 1067.", "review"),
    (44, "Refund 1 spoiled Full Cream Milk in order 1245.", "auto"),
    (18, "Refund the spoiled tomatoes in order 1097.", "late"),
    (57, "Remember that I prefer refunds to my original payment method.", "save"),
    (57, "Refund 1 damaged Multigrain Bread in order 1316.", "recall"),
]
GENERAL = ["Where is my latest order?", "How long does a UPI refund take?", "Show validation and retry."]


def _call(name, **args):
    return AIMessage(content="", tool_calls=[{"id": uuid.uuid4().hex, "name": name, "args": args}])


class DemoModel:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages, config=None):
        if config is None:
            return AIMessage(content="Earlier rehearsal turns omitted.")
        start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        question = messages[start].content.strip()
        cid = int(config["configurable"]["customer_id"])
        case = next((name for customer, q, name in CASES if q == question and cid == customer), "")
        last = messages[-1]
        if not isinstance(last, ToolMessage):
            if question == GENERAL[0]:
                return _call("list_orders", limit=1)
            if question == GENERAL[1]:
                return _call("search_policies", query="UPI refund timeline business days")
            if question == GENERAL[2]:
                return _call("list_orders", limit=100)
            if case == "save":
                return _call("remember_preference", key="preferred_refund_method", value="original")
            if case:
                return _call("get_order_details", order_id=int(question.split()[-1].rstrip(".")))
            return AIMessage(content="This is a scripted rehearsal. Choose a sample for the signed-in customer.")
        data = json.loads(last.content)
        if isinstance(data, dict) and "error" in data:
            if data["error"] == "invalid_arguments" and question == GENERAL[2]:
                return _call("list_orders", limit=1)
            return AIMessage(content=f"Request stopped. {data.get('message', data['error'])}")
        if last.name == "list_orders":
            return AIMessage(content=f"Order {data[0]['order_id']} is {data[0]['status'].replace('_', ' ')}.")
        if last.name == "search_policies":
            hit = next((row for row in data if "Refunds to UPI" in row["text"]), None)
            return AIMessage(content=f"{hit['policy']} · {hit['section']}\n{hit['text']}" if hit
                             else "I couldn't locate the UPI rule in the returned sections.")
        if last.name == "remember_preference":
            return AIMessage(content="Saved. Start a new conversation and select the bread refund.")
        if last.name == "get_order_details":
            product_id, qty, reason = {"review": (19, 3, "damaged"), "auto": (2, 1, "spoiled"),
                                       "late": (12, 1, "spoiled"), "recall": (17, 1, "damaged")}[case]
            method = "original" if '"preferred_refund_method": "original"' in messages[0].content else "wallet"
            return _call("request_refund", order_id=data["order_id"], items=[{"product_id": product_id, "qty": qty}],
                         reason=reason, method=method)
        if data["status"] == "not_eligible":
            return AIMessage(content="No eligible units. " + data["rejected_items"][0]["why"])
        if data["status"] == "rejected_by_supervisor":
            return AIMessage(content=f"The supervisor declined this refund. {data['note']}")
        return AIMessage(content=f"Order {data['order_id']} · Rs {data['amount']:.2f} refunded "
                         f"({data['method']}, {data['eta']}).")
