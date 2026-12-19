"""Use this turn's trusted service evidence for refund confirmations."""
from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, ToolMessage

# Conservative English fallback for an apparent payment claim without a receipt.
# This is a display safeguard, never an authorization mechanism.
_CLAIM = re.compile(
    r"\b(?:refunded|credited|reimbursed)\b|"
    r"\brefund\b.{0,80}\b(?:issued|approved|processed|completed|successful|initiated)\b|"
    r"\b(?:issued|approved|processed|completed|initiated)\b.{0,40}\brefund\b",
    re.I | re.S,
)


def current_turn(messages):
    start = next((i for i in range(len(messages) - 1, -1, -1)
                  if isinstance(messages[i], HumanMessage)), 0)
    return messages[start:]


def cancellation_confirmed(messages, order_id: int) -> bool:
    """Require an explicit command naming this order before a cancellation."""
    text = str(current_turn(messages)[0].content).strip()
    command = (rf"(?:please\s+)?cancel\s+(?:(?:my|the)\s+)?(?:order\s*)?#?{order_id}"
               r"(?:\s+(?:please|now))?(?:,\s*i ordered by mistake)?[.!]?")
    return bool(re.fullmatch(command, text, re.I))


def product_conflict(messages, args):
    """Block an extra or different product when full names are available.

    The model may interpret descriptions and synonyms, so ambiguous single
    products still need an explicit confirmation flow in a real deployment.
    """
    turn = current_turn(messages)
    wanted = {line.product_id for line in args.items}
    for msg in reversed(turn):
        if not isinstance(msg, ToolMessage) or msg.name != "get_order_details":
            continue
        data = json.loads(msg.content)
        if data.get("order_id") != args.order_id:
            continue
        spoken = str(turn[0].content).casefold()
        named = {p["product_id"] for p in data["items"] if p["name"].casefold() in spoken}
        return (bool(named) and not wanted.issubset(named)) or (len(wanted) > 1 and not named)
    return len(wanted) > 1


def refund_reply(messages, draft: str) -> str:
    """Keep a payment acknowledgement consistent with the service, including partial refunds."""
    turn = current_turn(messages)
    clarification = None
    for message in reversed(turn):
        if isinstance(message, ToolMessage) and message.name == "cancel_order":
            cancel = json.loads(message.content)
            if cancel.get("error") == "confirmation_required":
                clarification = cancel["message"]
            continue
        if not isinstance(message, ToolMessage) or message.name != "request_refund":
            continue
        result = json.loads(message.content)
        status = result.get("status")
        if status == "refunded":
            items = ", ".join(f"{x['qty']} × {x['name']}" for x in result["items"])
            method = "wallet" if result["method"] == "wallet" else "original payment method"
            text = (f"Order {result['order_id']} · Rs {result['amount']:.2f} refunded for {items}. "
                    f"Destination is your {method}, {result['eta']}.")
            if result.get("rejected_items"):
                text += " Excluded items — " + "; ".join(x["why"] for x in result["rejected_items"])
            return text
        if status == "rejected_by_supervisor":
            return f"The supervisor declined the refund for order {result['order_id']}. " + (
                result.get("note") or "You can request a support ticket.")
        if status == "not_eligible":
            return "No eligible units. " + ". ".join(item["why"] for item in result["rejected_items"])
        if result.get("error") in ("quote_expired", "quote_outdated", "service_unavailable"):
            return result["message"]
    if clarification and (not isinstance(draft, str) or "cancel" in draft.lower()):
        return clarification
    # No successful tool receipt. Avoid reproducing invented status claims in
    # refund conversations, while still allowing informational policy answers.
    if isinstance(draft, str) and _CLAIM.search(draft):
        names = {m.name for m in turn if isinstance(m, ToolMessage)}
        if "cancel_order" not in names and ("search_policies" not in names or "request_refund" in names):
            return "I cannot confirm a refund from this request. Please check the order or ask for a support ticket."
    return draft
