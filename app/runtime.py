"""Runs conversation turns and approval decisions against the compiled graph."""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from threading import Lock
from dataclasses import asdict, dataclass, field

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from .config import settings
from .db import Approval, ThreadOwner, session_factory
from .orders import OrderError

# One worker in the demo. Keep concurrent writes to the same graph thread apart
# without holding a SQLAlchemy connection while the model runs.
_locks = [Lock() for _ in range(256)]


@contextmanager
def _turn(thread_id):
    lock = _locks[hash(thread_id) % len(_locks)]
    if not lock.acquire(blocking=False):
        raise OrderError("busy", "A turn is already running. Please retry.")
    try:
        yield
    finally:
        lock.release()



@dataclass
class TurnResult:
    thread_id: str
    reply: str
    status: str  # done | awaiting_approval
    pending_approval: dict | None = None
    tool_calls: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0
    tokens: dict = field(default_factory=dict)
    resumed_result: dict | None = None


class AgentRuntime:
    def __init__(self, graph, callbacks: list | None = None, db_url: str | None = None):
        self.graph = graph
        self.callbacks = callbacks or []
        self.Session = session_factory(db_url)

    def _config(self, thread_id: str, customer_id: int) -> dict:
        return {"configurable": {"thread_id": thread_id, "customer_id": customer_id},
                "callbacks": self.callbacks, "recursion_limit": 40,
                "metadata": {"langfuse_session_id": thread_id, "langfuse_user_id": str(customer_id)}}

    def _claim(self, thread_id: str, customer_id: int) -> None:
        """Bind a thread to its customer on first use; refuse access from anyone else."""
        with self.Session.begin() as s:
            row = s.get(ThreadOwner, thread_id)
            if row is None:
                s.add(ThreadOwner(thread_id=thread_id, customer_id=customer_id, created_at=settings.now()))
            elif row.customer_id != customer_id:
                raise PermissionError("This conversation belongs to another customer")

    def chat(self, customer_id: int, message: str, thread_id: str | None = None) -> TurnResult:
        thread_id = thread_id or uuid.uuid4().hex
        with _turn(thread_id):
            return self._chat(customer_id, message, thread_id)

    def _chat(self, customer_id, message, thread_id):
        self._claim(thread_id, customer_id)
        with self.Session() as s:
            approval = s.get(Approval, thread_id)
            if approval and approval.status == "processing":
                raise OrderError("processing", "Supervisor review is being completed.")
        cfg = self._config(thread_id, customer_id)
        existing = self.graph.get_state(cfg)
        before = len((existing.values or {}).get("messages", [])) if existing else 0
        if existing and existing.next and "approval" in existing.next:
            return self._result(thread_id, cfg, 0.0, before,
                                override="Your refund request is still waiting for a supervisor. I'll update you once it's reviewed.")
        t0 = time.perf_counter()
        # A summary can remove old messages. Locate this turn by id, never by
        # a stale list length from before compaction.
        before = uuid.uuid4().hex
        self.graph.invoke({"messages": [HumanMessage(message, id=before)]}, cfg)
        return self._result(thread_id, cfg, (time.perf_counter() - t0) * 1000, before)

    def decide(self, thread_id: str, approved: bool, reviewer: str, note: str | None = None,
               quote_id: str | None = None) -> TurnResult:
        """Keep the original decision across a process restart or provider failure."""
        with _turn(thread_id):
            return self._decide(thread_id, approved, reviewer, note, quote_id)

    def _decide(self, thread_id, approved, reviewer, note, expected_quote):
        from .tools.definitions import client

        t0 = time.perf_counter()
        with self.Session.begin() as s:
            a = s.get(Approval, thread_id, with_for_update=True)
            if not a or a.status not in ("pending", "processing"):
                raise LookupError("No pending approval for this conversation")
            if not a.quote_id or (expected_quote and a.quote_id != expected_quote):
                raise OrderError("stale_approval", "Refresh the queue and review the current quote.")
            cfg = self._config(thread_id, a.customer_id)
            state = self.graph.get_state(cfg)
            quote_id = a.quote_id
            pending = (state.values or {}).get("pending_refund")
            paused = "approval" in state.next
            if not state.values or (a.status == "pending" and not paused) or (
                paused and (not pending or pending["quote"]["quote_id"] != quote_id)
            ):
                raise OrderError("missing_checkpoint", "No matching paused conversation. Check checkpoint storage.")
            target = "approved" if approved else "rejected"
            if a.status == "processing":
                original, _, note = (a.note or "").partition(": ")
                if target != original:
                    raise OrderError("decision_conflict", "A different decision is already recorded.")
                reviewer = a.reviewer
            else:
                a.status, a.reviewer = "processing", reviewer
                a.note = f"{target}: {note or ''}"[:2000]

        # On retry after a provider failure, the payment result may already
        # exist in the checkpoint. Include it in the supervisor receipt.
        prior = state.values.get("messages", [])
        before = len(prior)
        if not paused:
            for i in range(len(prior) - 1, -1, -1):
                if isinstance(prior[i], ToolMessage) and prior[i].name == "request_refund":
                    before = i
                    break
        if paused:
            client().decide_quote(quote_id, approved, reviewer)
            self.graph.invoke(Command(resume={"approved": approved, "reviewer": reviewer, "note": note}), cfg)
        elif state.next:
            # The refund tool finished but the final model call failed.
            self.graph.invoke(None, cfg)
        with self.Session.begin() as s:
            a = s.get(Approval, thread_id, with_for_update=True)
            if a.quote_id != quote_id:
                raise OrderError("stale_approval", "The queue changed during review.")
            a.status = target
        result = self._result(thread_id, cfg, (time.perf_counter() - t0) * 1000, before)
        messages = self.graph.get_state(cfg).values["messages"]
        result.resumed_result = next((_safe_json(m.content) for m in messages[before:]
                                      if isinstance(m, ToolMessage) and m.name == "request_refund"), None)
        return result

    def pending_approvals(self) -> list[dict]:
        with self.Session() as s:
            rows = s.query(Approval).filter(Approval.status.in_(("pending", "processing"))).order_by(Approval.created_at)
            return [{"thread_id": r.thread_id, "customer_id": r.customer_id, "refund": json.loads(r.payload),
                     "status": r.status, "decision": (r.note or "").partition(":")[0] if r.status == "processing" else None,
                     "created_at": r.created_at.isoformat()} for r in rows]

    def _require_owner(self, thread_id: str, customer_id: int):
        with self.Session() as s:
            owner = s.get(ThreadOwner, thread_id)
            if not owner:
                raise LookupError("Unknown conversation")
            if owner.customer_id != customer_id:
                raise PermissionError("This conversation belongs to another customer")

    def review(self, thread_id: str, customer_id: int) -> dict:
        self._require_owner(thread_id, customer_id)
        with self.Session() as s:
            row = s.get(Approval, thread_id)
            if not row or row.status not in ("approved", "rejected"):
                return {"done": False}
        history = self.history(thread_id, customer_id)
        return {"done": True, "reply": history[-1]["content"] if history and history[-1]["role"] == "assistant"
                else "Review complete. Check the order for details."}

    def history(self, thread_id: str, customer_id: int) -> list[dict]:
        self._require_owner(thread_id, customer_id)
        st = self.graph.get_state(self._config(thread_id, customer_id))
        out = []
        for m in (st.values or {}).get("messages", []):
            if isinstance(m, HumanMessage):
                out.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage) and m.content:
                out.append({"role": "assistant", "content": m.content})
        return out

    def _result(self, thread_id, cfg, latency_ms, before, override=None) -> TurnResult:
        st = self.graph.get_state(cfg)
        msgs = st.values.get("messages", [])
        if isinstance(before, str):
            before = next(i for i, m in enumerate(msgs) if m.id == before)
        new = msgs[before:]
        calls, tokens = [], {"input": 0, "output": 0}
        results = {m.tool_call_id: m.content for m in new if isinstance(m, ToolMessage)}
        for m in new:
            if isinstance(m, AIMessage):
                for c in m.tool_calls:
                    calls.append({"name": c["name"], "args": c["args"], "result": _safe_json(results.get(c["id"]))})
                u = getattr(m, "usage_metadata", None) or {}
                tokens["input"] += u.get("input_tokens", 0)
                tokens["output"] += u.get("output_tokens", 0)
        pending = None
        if st.interrupts:
            pending = st.interrupts[0].value
            with self.Session.begin() as s:
                row = s.get(Approval, thread_id)
                if not row or row.status not in ("pending", "processing"):
                    s.merge(Approval(thread_id=thread_id, customer_id=pending["customer_id"], payload=json.dumps(pending),
                                     quote_id=pending.get("quote_id"), status="pending", reviewer=None, note=None, created_at=settings.now()))
            reply = override or (f"Your refund of Rs {pending['amount']:.2f} for order {pending['order_id']} needs a quick "
                                 f"supervisor review ({pending.get('approval_reason')}). You’ll see the decision here after review.")
            return TurnResult(thread_id, reply, "awaiting_approval", pending, calls, round(latency_ms, 1), tokens)
        last_ai = next((m for m in reversed(msgs) if isinstance(m, AIMessage) and m.content), None)
        reply = override or (last_ai.content if last_ai else "")
        return TurnResult(thread_id, reply, "done", None, calls, round(latency_ms, 1), tokens)


def _safe_json(s):
    try:
        return json.loads(s) if s else None
    except (TypeError, json.JSONDecodeError):
        return s


def as_dict(r: TurnResult) -> dict:
    return asdict(r)
