"""Print the actual LangGraph node outputs for one isolated rehearsal, without credentials."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", default="approve",
                        choices=["approve", "reject", "auto", "late", "correct", "policy", "memory"])
    args = parser.parse_args()
    with TemporaryDirectory(prefix="agentdesk-trace-") as folder:
        os.environ.update(DATABASE_URL=f"sqlite:///{Path(folder) / 'trace.db'}", REDIS_URL="",
                          SERVICE_BASE_URL="", VECTOR_BACKEND="memory", EMBEDDING_BACKEND="hash",
                          AGENTDESK_NOW="2026-11-20T09:00:00", AUTO_REFUND_LIMIT="500",
                          LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
        from langchain_core.callbacks import BaseCallbackHandler
        from langgraph.checkpoint.memory import InMemorySaver

        from app.agent import build_graph
        from app.demo import CASES, GENERAL, DemoModel
        from app.orders import OrderService
        from app.runtime import AgentRuntime
        from app.seed import seed

        class Trace(BaseCallbackHandler):
            def __init__(self):
                self.nodes = {}

            def on_chain_start(self, serialized, inputs, *, run_id, name=None, **kwargs):
                if name in ("prepare", "agent", "tools", "approval"):
                    self.nodes[run_id] = name
                    print(f"\n→ {name}")

            def on_chain_end(self, outputs, *, run_id, **kwargs):
                if run_id not in self.nodes or not isinstance(outputs, dict):
                    return
                for message in outputs.get("messages", []):
                    calls = getattr(message, "tool_calls", [])
                    if calls:
                        for call in calls:
                            print(f"  call {call['name']} {json.dumps(call['args'])}")
                    else:
                        print(f"  {message.type}  {message.content}")
                if outputs.get("pending_refund"):
                    quote = outputs["pending_refund"]["quote"]
                    print(f"  reserved  Rs {quote['amount']:.2f} · {quote['status']}")
                if "tool_rounds" in outputs:
                    print("  tool rounds", outputs["tool_rounds"])

        seed()
        rt = AgentRuntime(build_graph(DemoModel(), InMemorySaver()), callbacks=[Trace()])
        svc = OrderService()
        cases = {"approve": [CASES[0]], "reject": [CASES[0]], "auto": [CASES[1]],
                 "late": [CASES[2]], "correct": [(13, GENERAL[2], "")],
                 "policy": [(13, GENERAL[1], "")], "memory": CASES[3:]}
        print("Scripted model · temporary SQLite · in-memory checkpoints, preferences and retrieval")
        for cid, question, _ in cases[args.case]:
            print(f"\nCustomer {cid} · {question}")
            print("Wallet before", svc.customer(cid)["wallet_balance"])
            r = rt.chat(cid, question)
            print("HTTP-style status", r.status)
            if r.pending_approval:
                qid = r.pending_approval["quote_id"]
                print("Paused. Wallet still", svc.customer(cid)["wallet_balance"])
                print("Supervisor decision", args.case)
                r = rt.decide(r.thread_id, args.case == "approve", "practice-supervisor",
                              "Insufficient evidence" if args.case == "reject" else "Checked", quote_id=qid)
                print("Stored quote", svc.get_quote(cid, qid).status)
            print("Reply", r.reply)
            print("Wallet after", svc.customer(cid)["wallet_balance"])


if __name__ == "__main__":
    main()
