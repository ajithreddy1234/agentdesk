"""Start and restart isolated API processes against compose.verify.yml (localhost only)."""
import os
import subprocess
import sys
import time
from contextlib import contextmanager

import httpx

URL = "http://127.0.0.1:18037"
PG = "agentdesk:agentdesk@127.0.0.1:55762/agentdesk_test"
ENV = dict(os.environ, DATABASE_URL="postgresql+psycopg2://" + PG, CHECKPOINT_URL="postgresql://" + PG,
           REDIS_URL="redis://127.0.0.1:56392/0", AGENT_MODE="demo", SERVICE_BASE_URL=URL,
           AGENTDESK_NOW="2026-11-20T09:00:00", VECTOR_BACKEND="pgvector", AUTH_SECRET="fixture-only",
           SERVICE_TOKEN="test-internal", DEMO_CUSTOMER_PASSWORD="demo-customer",
           SUPERVISORS="supervisor:demo-supervisor", AUTO_REFUND_LIMIT="500")
# This test is deliberately independent of .env and never resets an application DB.
ENV["EMBEDDING_BACKEND"] = os.getenv("EMBEDDING_BACKEND", "sentence-transformers")
for key in ("LANGFUSE_SECRET_KEY", "OPENROUTER_API_KEY", "LLM_API_KEY", "TAVILY_API_KEY"):
    ENV.pop(key, None)
ENV.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false", MAX_TOOL_ROUNDS="8")


@contextmanager
def server(index):
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "18037",
                          "--log-level", "warning"], env=dict(ENV, INDEX_POLICIES_ON_START=index))
    try:
        with httpx.Client(base_url=URL, timeout=45, trust_env=False) as c:
            for _ in range(360):
                if p.poll() is not None:
                    raise RuntimeError("Server process exited")
                try:
                    if c.get("/health").json()["demo"]:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(.5)
            else:
                raise RuntimeError("Server did not start")
            yield c
    finally:
        p.terminate()
        p.wait(timeout=30)


def login(c, cid=None):
    if cid:
        r = c.post("/auth/customer", json={"customer_id": cid, "password": "demo-customer"})
    else:
        r = c.post("/auth/supervisor", json={"username": "supervisor", "password": "demo-supervisor"})
    return {"Authorization": "Bearer " + r.raise_for_status().json()["token"]}


def prompt(c, headers, i):
    question = c.get("/demo/prompts", headers=headers).raise_for_status().json()[i]
    return c.post("/chat", headers=headers, json={"message": question}).raise_for_status().json()


def main():
    subprocess.run([sys.executable, "-m", "app.seed", "--if-empty"], env=ENV, check=True)
    with server("true") as c:
        auth, reviewer, memory = login(c, 13), login(c), login(c, 57)
        assert "2 business days" in prompt(c, auth, -2)["reply"]
        assert prompt(c, auth, -1)["tool_calls"][0]["result"]["error"] == "invalid_arguments"
        assert "Saved" in prompt(c, memory, 0)["reply"]
        assert c.get("/approvals", headers=auth).status_code == 403
        assert "24 hours" in prompt(c, login(c, 18), 0)["reply"]
        small = prompt(c, login(c, 44), 0)
        assert small["tool_calls"][-1]["result"]["amount"] == 72 and small["status"] == "done"
        turn = prompt(c, auth, 0)
        assert turn["status"] == "awaiting_approval" and turn["pending_approval"]["amount"] == 885
        tid, quote = turn["thread_id"], turn["pending_approval"]["quote_id"]
        print("PASS policy, correction, roles, deadline, auto refund, interrupt. Stopping API.", flush=True)
    with server("false") as c:
        assert c.get("/approvals", headers=reviewer).json()[0]["thread_id"] == tid
        decision = {"approved": True, "quote_id": quote}
        path = "/approvals/" + tid
        r = c.post(path, headers=reviewer, json=decision).raise_for_status().json()
        assert r["resumed_result"]["amount"] == 885 and r["status"] == "done"
        assert c.post(path, headers=reviewer, json=decision).status_code == 404
        assert c.get("/chat/" + tid, headers=auth).json()[-1]["content"] == r["reply"]
        assert "original" in prompt(c, memory, 1)["reply"]
        profile = c.get("/svc/customers/13", headers={"X-Service-Token": ENV["SERVICE_TOKEN"]}).json()
        assert profile["wallet_balance"] == 1419.57
        print("PASS restart, Postgres resume, REST apply, replay protection, wallet, history and Redis.")


if __name__ == "__main__":
    main()
