"""A disposable, loopback-only AgentDesk demo. No cloud credentials required."""
import argparse
import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8003)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="agentdesk-practice-") as tmp:
        for key in ("SERVICE_BASE_URL", "CHECKPOINT_URL", "REDIS_URL", "TAVILY_API_KEY",
                    "OPENROUTER_API_KEY", "LLM_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
            os.environ.pop(key, None)
        os.environ.update(AGENT_MODE="demo", EMBEDDING_BACKEND="hash", VECTOR_BACKEND="memory",
                          DATABASE_URL=f"sqlite:///{Path(tmp) / 'demo.db'}", AUTH_SECRET=secrets.token_hex(32),
                          SERVICE_TOKEN=secrets.token_hex(32), DEMO_CUSTOMER_PASSWORD="demo-customer",
                          SUPERVISORS="supervisor:demo-supervisor", AGENTDESK_NOW="2026-11-20T09:00:00",
                          AUTO_REFUND_LIMIT="500", LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
        import uvicorn

        from app.seed import seed

        seed()
        print(f"Practice at http://127.0.0.1:{args.port} · restart for fresh orders.")
        uvicorn.run("app.main:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
