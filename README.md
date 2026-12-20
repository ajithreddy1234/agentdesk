# AgentDesk

A grocery support prototype built with LangGraph, FastAPI, PostgreSQL, pgvector, Redis and Docker. A model can call eight typed tools. The order service calculates refund amounts, and a supervisor can resume a large claim after an API restart. The data, store, phone numbers and wallet are fictional. No real payment provider is connected.

**Verified locally** · 91 automated tests passed on the host and in Docker. The complete guided application passed 120/120 synthetic task checks and 120/120 scenario-level tool checks. The separate judge averaged 5.00/5 but missed two of three deliberately incorrect payment claims in an extra control test. Graph-turn p95 was 1.451 s. These development cases use templated questions. [See the evaluation setup and limitations](docs/RESULTS.md).

**Start with customer 13 and order 1067.** Three damaged bags of atta cost ₹885. The order total is ₹1,215 because the order also contains dal. The wallet stays at ₹534.57 while the refund waits for review. Approval takes it to ₹1,419.57.

[Code walkthrough](docs/WALKTHROUGH.md) · [Interview practice](docs/INTERVIEW.md) · [Verification and limitations](docs/RESULTS.md) · [Interactive flowchart source](app/static/learn.html)

## Use live local AI on Docker Desktop

The tested local configuration uses Ollama with `llama3.1:8b` on the host, plus FastAPI, PostgreSQL, pgvector and Redis in containers. Start Docker Desktop and Ollama first. The local judge also needs `qwen2.5:3b` for evaluation. The launcher checks for the actor model before it starts the stack.

```bash
python3 -m scripts.local_stack start
```

Open [the live console](http://127.0.0.1:8004). Sign in as customer **13** with `demo-customer`. Try “Refund all three damaged bags of atta in order 1067.” Sign in separately as `supervisor` with `demo-supervisor` to review it. Each approval changes persistent synthetic records. For a read-only example use “How long does a UPI refund take?” or “Show me order 1067.”

The launcher creates a private, ignored `.env.ollama` on first use. It selects the local model, a fixed demo clock, a four-round limit and Wikipedia search. Only use fictional data. “Search the web for Unified Payments Interface” sends the search phrase to English Wikipedia. Use `python3 -m scripts.local_stack stop` to preserve the database while stopping the containers. Use `python3 -m scripts.local_stack rebuild` after source changes. A new installation downloads packages and the BGE model during its first Docker build.

## Run a local rehearsal

Use Python 3.12. From this directory on macOS or Linux, create an isolated environment once.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.rehearse
```

Open [the console](http://127.0.0.1:8003) or [the interactive walkthrough](http://127.0.0.1:8003/learn). You can also open `app/static/learn.html` directly in a browser. Press Ctrl+C to stop the server. Every new rehearsal starts with fresh orders. Pass `--port 8004` if necessary.

1. Select customer **13** and sign in with `demo-customer`. Select the atta prompt, then send it. Expand the tool names.
2. Sign in on the right as `supervisor` with `demo-supervisor`. Review the proposed amount. Choose approve or reject.
3. Select **44** for a ₹72 automatic refund, **18** for an expired claim or **57** for a preference followed by a new conversation. Sign in again after changing customers.
4. Select **Show validation and retry** to watch the order limit change from 100 to 1.

The rehearsal uses real graph nodes, typed tools and a temporary SQLite database. Its model is scripted, with in-process checkpointing, preferences and hash-vector + BM25 retrieval. It does not evaluate an LLM. To see graph execution in the terminal, run `python -m scripts.trace approve`. Other options are `reject`, `auto`, `late`, `policy`, `memory` and `correct`.

## Run the full stack

Copy `.env.example` to `.env` once if it does not exist. Choose unique secrets for `AUTH_SECRET` and `SERVICE_TOKEN`. Each can be generated with `python -c "import secrets; print(secrets.token_hex(32))"`. Do not commit the values. Use only synthetic records.

- For a repeatable demo set `AGENT_MODE=demo` and `AGENTDESK_NOW=2026-11-20T09:00:00` **before the first seed**.
- For free-form chat set `AGENT_MODE=live`, supply `OPENROUTER_API_KEY`, and choose a tool-capable `LLM_MODEL`. Leave the time override empty for a real clock. A provider may charge for calls and receive the conversation context.
- Set `WEB_SEARCH_PROVIDER=wikipedia` for English Wikipedia or set `TAVILY_API_KEY` for Tavily. Langfuse callbacks require both platform keys. Keep tracing off for sensitive content.
- With a local Ollama endpoint from the Mac host, set `LLM_BASE_URL=http://127.0.0.1:11434/v1`, `LLM_API_KEY=ollama` with separate installed actor and judge names. Inside Docker Desktop use `http://host.docker.internal:11434/v1`. Remove any competing provider key when switching endpoints.

```bash
docker compose up --build
```

Open [localhost port 8003](http://127.0.0.1:8003). Port 8000 is internal. The app uses HTTP for the token-protected order service, Postgres checkpoints and business tables, Redis preferences, BGE-small vectors and PostgreSQL full-text ranking. Initial builds download model weights. The Compose database and Redis use persistent named volumes. `python -m app.seed --if-empty` is the startup command. **Bare `python -m app.seed` resets business tables.** Reserve it for disposable data. Avoid mixing clocks or reusing checkpoints after resetting orders.

Without Docker, scripts read exported environment variables. The Python modules do not automatically parse `.env`. Use `python -m app.seed --if-empty` and `python -m uvicorn app.main:app --port 8003` for the configured host setup. [Deployment notes](DEPLOY.md) explain the service boundaries.

## The graph

```mermaid
flowchart TD
  A[Customer token and message] --> B[Verify role and thread owner]
  B --> C[prepare · summarize if needed]
  C --> D[agent · classify intent or use the tool loop]
  D -->|final response| E[END]
  D -->|tool calls| F[tools · Pydantic validation]
  F -->|validation error| D
  F -->|lookup or action| G[Order service, search, ticket or memory]
  G -->|ToolMessage| D
  F -->|refund| H[Compute stored quote]
  H -->|ineligible| D
  H -->|auto| I[Lock, recheck and apply once per quote]
  H -->|review required| J[Reserve units and interrupt]
  J --> K[Postgres checkpoint and approval queue]
  K --> L[Supervisor role and matching quote ID]
  L --> M[Record decision and resume same thread]
  M -->|approved| I
  M -->|declined| N[Release reservation]
  N --> D
  I -->|verified receipt| D
```

| Tool | Main effect |
| --- | --- |
| `list_orders` | Recent customer orders with optional status and bounded limit |
| `get_order_details` | Owned products, paid unit prices and claims |
| `cancel_order` | Cancel a placed order and simulate prepaid credit |
| `request_refund` | Validate product lines, store a quote and optionally wait for review |
| `search_policies` | Retrieve up to four policy sections by reciprocal rank fusion |
| `web_search` | Explicit public queries via Tavily or English Wikipedia |
| `escalate_to_human` | Open a categorized ticket |
| `remember_preference` | Store one allowed preference by customer ID |

In live mode [the planner](app/planning.py) asks the model for a validated intent on routine requests. Python resolves the order and affected line against the signed-in account. Policy replies quote the first fused passage with its source. Refund replies use the service receipt. Complex requests can enter the model’s tool loop. An unconfirmed refund from that loop cannot bypass item resolution. The guided refund path handles one named item and one explicit order per request. If the choice or quantity is unclear, restate the complete request. A preference saved in Redis can carry to another thread.

The agent node handles explicit English reports of illness after consumption with a rule that requests a food-safety ticket before model inference. The tool still validates arguments. The support number is fictional. This narrow safeguard can miss rephrased reports or flag ambiguous wording.

Before a cancellation reaches the service, the graph requires a direct English command containing the matching order ID, such as `Cancel order 1234`. Ambiguous wording requires confirmation.

The automatic limit is ₹500 per order, including already-paid refunds. A third approved-complaint request within 30 days also requires review. Quotes have a 24-hour lifetime, separate from the product return window. The synthetic policy corpus describes the default limit. Keep the documents and labels in sync if you change it.

## Check the implementation

```bash
python -m pytest -q
python -m eval.scenarios
```

The tests and scenario generator use isolated data. No paid key is required. To test recovery, use an unused local test project with ports 55762, 56392 and 18037 available. This test launches two consecutive API processes on the host. The containers use temporary storage. The first BGE run may download weights.

```bash
docker compose -p agentdesk_verify -f compose.verify.yml up -d --wait
python -m scripts.check_stack
DATABASE_URL=postgresql+psycopg2://agentdesk:agentdesk@127.0.0.1:55762/agentdesk_test python -m eval.retrieval > retrieval.json
docker compose -p agentdesk_verify -f compose.verify.yml down
```

Use fresh verification containers for each run. The retrieval benchmark is read-only and expects a populated `policy_chunks` table. When the main stack is running, `docker compose exec -T app python -m eval.retrieval` also works.

## Verify the saved evaluation

```bash
python -m scripts.check_results
```

This recomputes the headline numbers from all 120 saved rows, including the nearest-rank p95 over individual turns. It requires only Python. See the [test report](docs/RESULTS.md) for model versions, coverage, limitations and the earlier baseline.

## Evaluate the live model

Run from a shell with provider variables exported or use `docker compose exec app` before the Python command. The runner always constructs a live model, including when the console is in rehearsal mode. These calls may consume paid tokens. `--no-judge` skips only the separate scoring pass.

```bash
python -m eval.run_eval --tag smoke --only order_status,refund_auto --limit 3 --no-judge
python -m eval.run_eval --tag baseline
python -m eval.run_eval --tag revision --compare baseline
```

The 120 cases span 12 categories. Each gets a copy of a temporary SQLite seed, an in-memory graph and isolated preferences. Policy search uses the in-memory store, and outbound web search is disabled. The live report measures the model and tool workflow. The Postgres ranking and restart tests are separate. See [results](docs/RESULTS.md) for the evidence and limitations.

Progress is written to `eval/results/<tag>.progress.jsonl`. The final JSON contains per-case failures, replies, calls, task success, scenario-level tool accuracy, faithfulness ratings and coverage, token usage and turn p50/p95. Use a fresh tag for each run. Empty judge results are excluded from the mean. CI runs offline tests and a container-backed checkpoint restart with hash embeddings. With a provider secret, pull requests also run the live evaluation against a task-success threshold of 80%. The provider key is scoped to that step. Push checks run offline tests and verify the saved report without paid inference.

## API reference

| Request | Credential | Body or purpose |
| --- | --- | --- |
| POST /auth/customer | Demo login | `customer_id` and `password` |
| POST /auth/supervisor | Supervisor login | `username` and `password` |
| POST /chat | Customer bearer | `message` and optional `thread_id` |
| GET /chat/{thread_id} | Owner bearer | Retained customer-facing messages |
| GET /chat/{thread_id}/review | Owner bearer | Poll for review completion |
| GET /approvals | Supervisor bearer | Pending and recoverable processing decisions |
| POST /approvals/{thread_id} | Supervisor bearer | Required `quote_id`, strict boolean `approved` and optional `note` |
| /svc/* | X-Service-Token | Internal customer, order, quote and ticket operations |
| GET /health | None | Configuration summary, without secret values |

The decision endpoint now requires the full current quote ID. Old clients that send only the boolean must be updated. The bundled console handles this. See [FastAPI’s local API explorer](http://127.0.0.1:8003/docs) while running the app.
