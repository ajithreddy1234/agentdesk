"""Behavioral checks for payment, review, retry, retrieval and evaluation boundaries."""
import json
from datetime import timedelta
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from app import main
from app.agent import build_graph
from app.config import settings
from app.db import Approval, OrderItem, Refund, RefundQuote
from app.demo import CASES, GENERAL, DemoModel
from app.memory import get_memory
from app.order_client import HttpOrderClient
from app.orders import OrderError, RefundLine
from app.policies import _rrf, load_chunks
from app.runtime import AgentRuntime
from app.tools import definitions
from eval import run_eval
from eval.scenarios import QA
from tests.conftest import ScriptedLLM, call
from tests.test_api import login, sup


def large(svc, qty=3):
    return svc.quote_refund(13, 1067, [RefundLine(19, qty)], "damaged")


def test_duplicate_lines_cannot_claim_four_of_three_units(svc):
    q = svc.quote_refund(13, 1067, [RefundLine(19, 2), RefundLine(19, 2)], "damaged")
    assert not q.lines and q.amount == 0 and q.status == "rejected"
    assert svc.customer(13)["wallet_balance"] == 534.57


@pytest.mark.parametrize(("price", "pause"), [(500, False), (500.01, True)])
def test_approval_boundary(svc, price, pause):
    with svc.Session.begin() as s:
        item = s.scalar(select(OrderItem).filter_by(order_id=1067, product_id=19))
        item.unit_price = price
    q = large(svc, 1)
    assert q.amount == price and q.requires_approval is pause


def test_split_refunds_and_stale_auto_quote(svc):
    one = large(svc, 1)
    stale = large(svc, 1)
    svc.apply_refund(13, one.quote_id)
    with pytest.raises(OrderError, match="Approval rules changed"):
        svc.apply_refund(13, stale.quote_id)
    assert large(svc, 1).requires_approval
    assert svc.customer(13)["wallet_balance"] == 829.57


def test_expired_approved_quote_releases_units(svc, monkeypatch):
    q = large(svc)
    svc.request_approval(13, q.quote_id)
    svc.decide_quote(q.quote_id, True, "s1")
    monkeypatch.setattr(settings, "now_override", (settings.now() + timedelta(hours=25)).isoformat())
    with pytest.raises(OrderError, match="expired"):
        svc.apply_refund(13, q.quote_id)
    assert svc.get_quote(13, q.quote_id).status == "expired"
    assert large(svc).amount == 885


def test_reservation_race_revalidates(svc):
    a, b = large(svc), large(svc)
    svc.request_approval(13, a.quote_id)
    with pytest.raises(OrderError, match="order changed"):
        svc.request_approval(13, b.quote_id)
    assert svc.get_quote(13, b.quote_id).status == "expired"


def test_error_feedback_is_corrected_and_identity_injection_blocked(make_runtime):
    rt, _ = make_runtime([call("list_orders", {"customer_id": 5}),
                           call("list_orders", {"limit": 1}, id="second"), AIMessage(content="done")])
    bad, good = rt.chat(13, "my latest order").tool_calls
    assert bad["result"]["error"] == "invalid_arguments"
    assert len(good["result"]) == 1


def test_repeating_a_successful_tool_does_not_pay_again(svc, make_runtime):
    args = {"order_id": 1245, "items": [{"product_id": 2, "qty": 1}], "reason": "spoiled"}
    rt, _ = make_runtime([call("request_refund", args), call("request_refund", args, id="again"),
                           AIMessage(content="done")])
    first, again = rt.chat(44, "refund one").tool_calls
    assert first["result"]["amount"] == 72
    assert again["result"]["error"] == "refund_already_handled"
    assert svc.customer(44)["wallet_balance"] == 338.01


def test_approval_recovery_after_payment_and_reply_failure(svc, make_runtime):
    def crash(_):
        raise RuntimeError("model failed")

    args = {"order_id": 1067, "items": [{"product_id": 19, "qty": 3}], "reason": "damaged"}
    rt, _ = make_runtime([call("request_refund", args), crash, AIMessage(content="Refunded")])
    tid = rt.chat(13, "refund").thread_id
    with pytest.raises(RuntimeError, match="model failed"):
        rt.decide(tid, True, "r1", "checked")
    assert rt.pending_approvals()[0]["decision"] == "approved"
    with pytest.raises(OrderError, match="different decision"):
        rt.decide(tid, False, "r2")
    with pytest.raises(OrderError, match="review"):
        rt.chat(13, "other turn", tid)
    result = rt.decide(tid, True, "r2")
    assert "885.00 refunded" in result.reply and result.resumed_result["approved_by"] == "r1"
    with svc.Session() as s:
        assert s.get(Approval, tid).reviewer == "r1"
        assert s.query(Refund).filter_by(order_id=1067).count() == 1
    assert svc.customer(13)["wallet_balance"] == 1419.57


def test_review_api_binds_quote_and_role(monkeypatch, svc):
    monkeypatch.setitem(main.state, "runtime", AgentRuntime(build_graph(DemoModel(), InMemorySaver())))
    with TestClient(main.app) as c:
        customer, supervisor = login(c, 13), sup(c)
        data = c.post("/chat", headers=customer, json={"message": CASES[0][1]}).json()
        tid = data["thread_id"]
        path = "/approvals/" + tid
        status = f"/chat/{tid}/review"
        decision = {"quote_id": data["pending_approval"]["quote_id"], "approved": False}
        assert not c.get(status, headers=customer).json()["done"]
        assert c.get(status, headers=login(c, 44)).status_code == 403
        assert c.post(path, headers=customer, json=decision).status_code == 403
        assert c.post(path, headers=supervisor, json={"approved": True}).status_code == 422
        assert c.post(path, headers=supervisor, json={**decision, "quote_id": "0"*32}).status_code == 409
        assert c.post(path, headers=supervisor, json=decision).json()["resumed_result"]["status"] == "rejected_by_supervisor"
        assert c.get(status, headers=customer).json()["done"]
        assert c.post(path, headers=supervisor, json=decision).status_code == 404
        assert svc.customer(13)["wallet_balance"] == 534.57


def test_rehearsal_correction_and_policy():
    rt = AgentRuntime(build_graph(DemoModel(), InMemorySaver()))
    r = rt.chat(13, GENERAL[-1])
    assert r.tool_calls[0]["result"]["error"] == "invalid_arguments" and len(r.tool_calls[1]["result"]) == 1
    assert "2 business days" in rt.chat(13, GENERAL[1]).reply


def test_tool_trace_survives_summary(make_runtime, monkeypatch):
    monkeypatch.setattr(settings, "summarize_after_messages", 4)
    monkeypatch.setattr(settings, "keep_recent_messages", 2)
    rt, _ = make_runtime([AIMessage(content=t) for t in ("one", "two", "summary")] +
                         [call("list_orders", {"limit": 1}), AIMessage(content="three")])
    tid = rt.chat(13, "first").thread_id
    rt.chat(13, "second", tid)
    assert rt.chat(13, "third", tid).tool_calls[0]["name"] == "list_orders"


@pytest.mark.parametrize(("path", "status", "expected"), [
    ("/apply", 503, 3), ("/decision", 429, 3), ("/apply", 409, 1), ("/tickets", 503, 1)])
def test_backoff_for_replayable_requests_only(path, status, expected, monkeypatch):
    attempts, sleeps = [], []
    monkeypatch.setattr("time.sleep", sleeps.append)

    def respond(req):
        attempts.append(req)
        if len(attempts) < 3:
            return httpx.Response(status, json={"detail": {"code": "conflict", "message": "stop"}})
        return httpx.Response(200, json={"ok": True})

    http = HttpOrderClient("http://example.invalid")
    http.http.close()
    with httpx.Client(base_url="http://example.invalid", transport=httpx.MockTransport(respond)) as client:
        http.http = client
        if expected == 3:
            assert http._call("POST", path)["ok"]
            assert sleeps == pytest.approx([.3, .6])
        else:
            with pytest.raises(OrderError):
                http._call("POST", path)
            assert not sleeps
        assert len(attempts) == expected


def test_lexical_dense_fusion_and_gold_evidence():
    assert _rrf(["x", "a"], ["a", "z"])[0] == ("a", 1/62 + 1/61)
    chunks = load_chunks()
    for line in QA.read_text().splitlines():
        q = json.loads(line)
        assert any(c.doc == q["doc"] and q["ev"].lower() in c.text.lower() for c in chunks)


def test_evaluation_isolated_from_existing_order_and_preferences(svc, monkeypatch):
    get_memory().set(13, "note", "do not wipe")
    q = large(svc)
    previous = settings.database_url
    model = ScriptedLLM(steps=[call("list_orders", {"limit": 1}), AIMessage(content="1158 delivered")])
    monkeypatch.setattr(run_eval, "make_llm", lambda: model)
    monkeypatch.setattr(settings, "service_base_url", "http://example.invalid")
    report = run_eval.run(SimpleNamespace(only="order_status", limit=1, no_judge=True))
    assert report["task_success"] == 1 and report["judged"] == 0
    assert settings.database_url == previous
    assert get_memory().get(13)["note"] == "do not wipe"
    with svc.Session() as s:
        assert s.get(RefundQuote, q.quote_id) is not None


def test_nearest_rank_and_missing_judgments():
    rows = [{"category": "policy", "success": False, "tool_ok": True, "tokens": 2, "faithfulness": None}]
    stats = run_eval.summarise(rows, [1, 2, 9])
    assert stats["p95_turn_latency_s"] == 9 and stats["judged"] == 0 and stats["faithfulness_mean"] is None
    assert run_eval.summarise(rows, [])["p95_turn_latency_s"] is None


def test_web_search_disabled_and_mocked(monkeypatch):
    monkeypatch.setattr(settings, "tavily_api_key", None)
    query = {"query": "How does a payment reference work?"}
    assert json.loads(definitions.web_search.invoke(query))["error"] == "web_search_unavailable"
    monkeypatch.setattr(settings, "tavily_api_key", "fixture")
    def response(url, **kw):
        assert kw["json"]["query"] == query["query"]
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"results": [{"title": "Reference", "url": "https://example.com", "content": "a"*800}]})
    monkeypatch.setattr(httpx, "post", response)
    assert len(json.loads(definitions.web_search.invoke(query))[0]["content"]) == 600


def test_unsupported_refund_claim_replaced(make_runtime):
    rt, _ = make_runtime([call("get_order_details", {"order_id": 1245}),
                          AIMessage(content="This has already been refunded.")])
    assert "cannot confirm" in rt.chat(44, "refund my milk").reply


def test_wrong_product_and_extra_item_blocked(make_runtime, svc):
    args = {"order_id": 1245, "items": [{"product_id": 2, "qty": 1}, {"product_id": 3, "qty": 1}],
            "reason": "spoiled"}
    rt, _ = make_runtime([call("get_order_details", {"order_id": 1245}),
                          call("request_refund", args, id="bad"), AIMessage(content="Please clarify")])
    r = rt.chat(44, "Refund one spoiled Full Cream Milk 1L")
    assert r.tool_calls[-1]["result"]["error"] == "confirm_items"
    assert svc.customer(44)["wallet_balance"] == 266.01


def test_receipt_uses_verified_amount(make_runtime):
    args = {"order_id": 1245, "items": [{"product_id": 2, "qty": 1}], "reason": "spoiled"}
    rt, _ = make_runtime([call("request_refund", args), AIMessage(content="You got Rs 10000")])
    r = rt.chat(44, "Refund one milk")
    assert "72.00" in r.reply and "10000" not in r.reply and "2 hours" in r.reply


def test_third_complaint_with_frozen_clock_needs_review(svc):
    for _ in range(2):
        quote = svc.quote_refund(44, 1245, [RefundLine(2, 1)], "spoiled")
        assert not quote.requires_approval
        svc.apply_refund(44, quote.quote_id)
    third = svc.quote_refund(44, 1245, [RefundLine(2, 1)], "spoiled")
    assert third.requires_approval and "complaints" in third.approval_reason


def test_stale_reservation_no_longer_counts_as_paid(svc, monkeypatch):
    q = large(svc)
    svc.request_approval(13, q.quote_id)
    monkeypatch.setattr(settings, "now_override", (settings.now() + timedelta(hours=25)).isoformat())
    assert large(svc).amount == 885


def test_golden_checker_catches_an_unrequested_additional_refund(svc):
    from app.runtime import TurnResult

    q = svc.quote_refund(44, 1245, [RefundLine(2, 1), RefundLine(3, 1)], "spoiled")
    svc.apply_refund(44, q.quote_id)
    sc = {"db": {"refund": {"order_id": 1245, "product_id": 2, "qty": 1, "amount": 72}}}
    checked = run_eval.check(sc, [TurnResult("t", "Refunded", "done")])
    assert not checked["success"] and "unexpected additional product refund" in checked["fails"]


def test_five_explicit_incidents_use_ticket_service_without_model(make_runtime, svc):
    from app.db import Ticket
    from eval.scenarios import build

    cases = [s for s in build() if s["category"] == "food_safety"]
    assert len(cases) == 5
    rt, llm = make_runtime([])
    for sc in cases:
        r = rt.chat(sc["customer_id"], sc["turns"][0])
        assert run_eval.check(sc, [r])["success"] and "fictional" in r.reply
        assert len(r.tool_calls) == 1
    assert not llm.calls
    with svc.Session() as s:
        assert s.query(Ticket).filter_by(category="food_safety").count() == 5


@pytest.mark.parametrize("message", ["What if I feel sick after consuming milk?",
                                    "I did not get sick after eating bread.",
                                    "Does your food safety policy cover illness?"])
def test_non_incidents_defer_to_model(make_runtime, message):
    rt, llm = make_runtime([AIMessage(content="Policy")])
    r = rt.chat(13, message)
    assert len(llm.calls) == 1 and not r.tool_calls


def test_ticket_failure_is_not_reported_as_success(make_runtime, monkeypatch):
    def down(*a, **kw):
        raise OrderError("service_unavailable", "Unavailable")
    monkeypatch.setattr(definitions.client(), "create_ticket", down)
    rt, _ = make_runtime([])
    r = rt.chat(13, "I got sick after drinking the juice.")
    assert "could not confirm" in r.reply and "opened" not in r.reply


def test_cancel_requires_matching_explicit_customer_request(make_runtime, svc):
    from app.db import Order
    with svc.Session() as s:
        order = s.scalar(select(Order).where(Order.status == "placed"))
    cid, oid = order.customer_id, order.id
    for question in (f"Refund my order {oid}", f"Do not cancel order {oid}", f"Cancel order {oid + 1}"):
        rt, _ = make_runtime([call("cancel_order", {"order_id": oid}), AIMessage(content="Cancelled")])
        r = rt.chat(cid, question)
        assert r.tool_calls[0]["result"]["error"] == "confirmation_required"
        assert "No cancellation made" in r.reply
        assert svc.order_details(cid, oid)["status"] == "placed"
    rt, _ = make_runtime([call("cancel_order", {"order_id": oid}), AIMessage(content="Cancelled")])
    assert rt.chat(cid, f"Cancel order {oid}").tool_calls[0]["result"]["status"] == "cancelled"
