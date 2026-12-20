"""A narrow fast path for explicit reports of illness after consuming a product.

This is a routing rule for a fictional support demo, not a medical classifier.
Other messages continue through the ordinary model and tools.
"""
import json
import re
import uuid

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# The ticket service and the failure fallback use the same fictional directory.
FOOD_CONTACT = {"team": "Quality team", "helpline": "1800-123-9999",
                "store": "FreshCart", "policy": "FreshCart Freshness and Quality Guarantee", "fictional": True}

_SUBJECT = re.compile(r"\b(?:i|we|my (?:son|daughter|child|wife|husband|partner|family|mother|father|baby|kids?))\b")
_ILLNESS = re.compile(r"\b(?:sick|ill|unwell|vomit(?:ed|ing)?|food poisoning|nauseous|diarrh[oe]+a)\b")
_CONSUMPTION = re.compile(r"\b(?:after|since|from)\s+(?:i |we |he |she |they )?"
                          r"(?:eating|ate|having|had|drinking|drank|consuming|consumed|tasting|tasted)\b")
_HYPOTHETICAL = re.compile(r"\b(?:what if|suppose|hypothetically|in case|if|would happen|could get)\b")
_NEGATED = re.compile(r"\b(?:not|never|no longer|wasn't|didn't|isn't|am not)\b.{0,22}\b(?:sick|ill|unwell|vomit\w*)\b")


def safety_route(last):
    """Return a tool proposal or a verified ticket acknowledgement, otherwise defer."""
    if isinstance(last, HumanMessage):
        text = str(last.content).strip()
        normalized = " ".join(text.lower().replace("’", "'").split())
        if (_SUBJECT.search(normalized) and _ILLNESS.search(normalized) and _CONSUMPTION.search(normalized)
                and not _HYPOTHETICAL.search(normalized) and not _NEGATED.search(normalized)):
            return AIMessage(content="", tool_calls=[{
                "name": "escalate_to_human", "args": {"category": "food_safety", "summary": text[:1000]},
                "id": "safety_" + uuid.uuid4().hex,
            }])
    if isinstance(last, ToolMessage) and last.name == "escalate_to_human":
        outcome = json.loads(last.content)
        if outcome.get("category") == "food_safety" or last.tool_call_id.startswith("safety_"):
            contact = outcome.get("contact") or FOOD_CONTACT
            if outcome.get("status") == "open" and outcome.get("ticket_id"):
                msg = f"I opened food safety ticket #{outcome['ticket_id']} for the {contact['team']}."
            else:
                msg = "I could not confirm a food safety ticket. Please contact the support team directly."
            return AIMessage(content=msg + f" {contact['store']} demo helpline {contact['helpline']} (fictional).")
    return None
