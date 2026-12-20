# Running AgentDesk safely

This repository is an interview and engineering prototype for synthetic grocery orders. Keep the built-in logins and sample customer directory on loopback. Treat every phone number and policy as fictional. No gateway, banking or fulfillment integration is present.

## Local services

- The default Compose project runs one API worker, PostgreSQL with pgvector, and Redis. The port mapping binds to 127.0.0.1. Use `AGENTDESK_PORT` for another host port, and `AGENTDESK_ENV_FILE` to supply a different env file.
- The service client calls the same application's /svc routes over HTTP. The API worker uses synchronous handlers. Load-test before increasing concurrency. Exhausting the request thread pool with waiting loopback calls can prevent those internal calls from completing.
- The app seeds synthetic data on an empty installation. The health endpoint reports model configuration only. Test actual chat, checkpoint recovery, service-token access and Redis before demonstrating the system.
- `docker compose stop` preserves the named volumes. Restart with `docker compose up -d`. For disposable practice sessions use `python -m scripts.rehearse`.
- A database upgrade adds nullable quote IDs to older approvals and refunds. A legacy pending approval without a verifiable quote should be reconciled manually. Never invent the missing ID.
- Run the live evaluation as a separate CLI process. It temporarily changes process-local settings. Keep the generated result files private if you adapt it to external data.

## Local builds without registry downloads during installation

The normal Docker build downloads the Python dependencies and BGE weights. The verified Mac build used a local BuildKit context called `assets`. This keeps large dependencies outside Git. To reproduce that path, provide a directory containing `wheels/` with the complete Linux CPython 3.12 dependency set for the target architecture, including CPU PyTorch, and `model/` with the cached BGE-small-en-v1.5 Hugging Face `refs/` and `snapshots/` directories. Resolve symlinks when copying a cache. Docker must already have access to the Python base image.

```bash
python3 -m scripts.local_stack start --assets /path/to/assets
```

The offline stage installs with `pip --no-index`, runs `pip check` and verifies that the embedding model loads without network access. The launcher creates `.env.ollama` with new signing and service secrets once. It uses a separate Docker Desktop project called `agentdesk_local_llama` on port 8004. Use `python3 -m scripts.local_stack stop` to leave its data intact.

## Before any real deployment

Replace shared passwords, public demo listings and example service secrets. Use trusted account identity, scoped access, private service networking, a separate supervisor interface, auditable decisions, rate limits and redacted telemetry. Protect the docs and health surfaces appropriately. Review data access, retention and removal across checkpoint history, model providers, traces and Redis. Avoid sending customer identifiers to public search.

Require explicit user confirmation of the proposed product, quantity, refund destination and cancellation. Enforce every advertised policy in the service or remove unsupported promises. Add integer or decimal accounting, an auditable payment ledger, provider-side idempotency, reconciliation and recovery for orphaned reservations. Plan migrations, tested backups, connection pooling, distributed thread serialization, per-operation deadlines and review-queue alerts.

Validate case-level failures on representative conversations and calibrate an independent judge. Test concurrency and recovery under realistic load. Until then use the synthetic demo with a human operator.
