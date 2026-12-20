# AgentDesk from the first message to the final receipt

A customer writes, “Refund all 3 damaged bags of atta in order 1067.” The order total is ₹1,215. The correct refund is ₹885. Before you learn any framework names, try to answer two questions. **Who calculates ₹885? Who can authorize it?**

The order service calculates the amount from the stored price. A supervisor authorizes this one because ₹885 is above the ₹500 automatic limit. A language model interprets the sentence and proposes calls. Python and the database enforce the checks.

## 1. Run one request before reading code

**Your first setup.** A repository is the project folder containing `README.md`, `app` and `tests`. Open a terminal there. A Python virtual environment keeps this project's packages separate from your other projects. For a fresh checkout with Python 3.12 installed on macOS or Linux, run these lines in order.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The first line creates the environment, the second selects its Python for this terminal, and the third installs the packages. On later visits only the activation line is needed. For the prepared local workspace, the included Mac launcher already selects its environment. If you are in the prepared project's root and want to run the traces directly, activate it with `source ../../work/venv/bin/activate`.

**Read the next command aloud.** In `python -m scripts.trace approve`, Python loads `scripts/trace.py` as a module. The argument `approve` tells it which scenario to run. Try just the first command, predict how rejection differs and then run the second. The remaining five show the other paths.

```bash
python -m scripts.trace approve
python -m scripts.trace reject
python -m scripts.trace auto
python -m scripts.trace late
python -m scripts.trace correct
python -m scripts.trace policy
python -m scripts.trace memory
```

Each command creates disposable synthetic orders. The model is scripted and the graph really runs. The arrows are emitted by a LangChain callback when a graph node starts. Look for two visits to **approval** in the first run. The first visit pauses. The second receives the decision. Check the wallet between them.

For a browser rehearsal run `python -m scripts.rehearse`, then open [the support console](http://127.0.0.1:8003). Choose customer 13, sign in with `demo-customer`, click the atta sample and send. Expand both tool names. Sign in on the right as `supervisor` with `demo-supervisor` and approve. The only data changed is the temporary demo database. Stop with Ctrl+C and relaunch for a fresh set of orders.

**Predict before trying the second command.** What happens to the balance if the reviewer declines? It stays ₹534.57. A declined quote releases the reserved stock. No approved refund row is written.

## 2. The vocabulary in plain English

| Term | Meaning in AgentDesk |
| --- | --- |
| API | A set of operations programs can request. The browser sends a chat message to FastAPI through HTTP. |
| JSON | Structured text with keys and values, used for the chat body, tool inputs and responses. |
| LLM | The language model. It can generate a reply or propose a named tool with arguments. Its output can be wrong. |
| Agent | The program that repeatedly asks the model what to do, runs allowed tools and feeds results back. |
| Tool | A named function the model can request. The server controls the available functions and their permissions. |
| Graph | A set of steps called nodes and routing rules called edges. A loop lets the model use newly discovered information. |
| State | The data moving through the workflow, including messages, a summary and the pending quote. |
| Thread | One conversation identified by an opaque ID. A customer can have several threads. |
| Checkpoint | A saved snapshot of graph progress. With the Postgres saver, a different process can resume the thread. |
| Quote | A stored proposal listing verified units, amount, reason and method. It can exist before any wallet credit. |
| Transaction | A group of database changes committed together. An exception normally causes the group to roll back. |
| Idempotency | Repeating a particular operation has the same effect as doing it once. Here, applying the same quote again returns its stored result. |
| RAG | Retrieval-augmented generation. Find relevant policy passages first, then give them to the model as evidence for its answer. |
| Embedding | A numerical representation of text. BGE-small turns a section or query into 384 coordinates for similarity search. |

## 3. Draw the architecture from memory

```text
Browser
  │ customer token + message                 supervisor token + quote ID
  ▼                                          │
FastAPI /chat                            /approvals/{thread_id}
  │ role + owner checks                      │
  ▼                                          ▼
AgentRuntime ──► prepare ──► agent ◄──────── approval
                             │  ▲              ▲
                     calls   │  │ evidence     │ review required
                             ▼  │              │
                           tools ──────────────┘
                             │
           ┌─────────────────┼──────────────────┐
           ▼                 ▼                  ▼
     order client        policy store         preferences
     /svc REST           BGE + pgvector       Redis
        │                + full-text          customer ID
        ▼
     order service ──► SQL business tables

No more tool calls → END → API returns a reply.
Postgres checkpoints track graph progress across the nodes.
Explicit public searches use Tavily or English Wikipedia.
```

The interactive version is in [the flowchart](../app/static/learn.html). The graph actually has four named nodes. The diagram expands what each one does internally. The order API runs in the same FastAPI application under `/svc`. Docker Compose starts three services, the app, PostgreSQL and Redis. The tool client uses HTTP in that configuration. In unit tests and quick rehearsal it directly calls the same Python service.

## 4. Follow the code in execution order

### Step 1 · Sign in

Read [app/auth.py](../app/auth.py) and [app/main.py](../app/main.py). Find `login_customer`, `issue`, `verify` and `require_customer`.

The customer posts a synthetic ID and password. FastAPI parses the JSON into a Pydantic model, the handler checks that a customer exists and verifies the demo password. The server issues a signed token carrying a role, subject and expiry. The subject for this example is customer 13.

```http
POST /chat
Authorization: Bearer <customer-token>
Content-Type: application/json

{"message":"Refund all 3 damaged bags of atta in order 1067."}
```

In `customer_id: int = Depends(require_customer)`, **Depends** tells FastAPI to call the dependency first and inject the result. A missing or invalid bearer token produces HTTP 401. A valid customer trying to open the supervisor queue gets 403. The demo token uses a signed payload and a signature, with an eight-hour default expiry. It is a custom format. The payload is readable. Keep secrets out of it.

**Why three kinds of credentials?** The customer can chat, a supervisor can review, and an internal client presents `X-Service-Token` to the order routes. Knowing an order number grants no authority. Demo credentials are shared and unsuitable for real customers.

### Step 2 · Open or restore a thread

Read [app/runtime.py](../app/runtime.py), especially `chat`, `_chat`, `_claim` and `_config`. A new chat gets a random thread ID. `threads` binds that ID to one customer. The runtime verifies ownership before fetching the graph state. A pending review gives an update and leaves the graph paused. A processing review blocks competing chat turns.

```python
cfg = {"configurable": {"thread_id": "T1", "customer_id": 13}}
```

This is a shortened example. The real config also sets callback metadata and the graph recursion limit. `T1` and `Q1` below are teaching labels. The real IDs contain 32 hexadecimal characters.

The runtime creates a `HumanMessage` with a unique ID, invokes the compiled graph, then locates this message in the resulting state. An ID matters because summarization can shrink the message list and invalidate an old numeric offset.

### Step 3 · Build and enter the graph

Open [app/agent.py](../app/agent.py). Read the last lines of `build_graph` first. They are the map of the program.

```python
g.add_edge(START, "prepare")
g.add_edge("prepare", "agent")
g.add_conditional_edges("agent", after_agent, ["tools", END])
g.add_conditional_edges("tools", after_tools, ["approval", "agent"])
g.add_edge("approval", "agent")
```

An ordinary edge always goes to its destination. A conditional edge calls a Python function that examines state. `after_agent` sends structured calls to tools. With no calls the turn ends. `after_tools` routes pending quotes to approval and other results back to the agent.

The nested functions capture the model passed to `build_graph`. This makes the same graph usable with a real model, a scripted test double or the rehearsal model. `compile(checkpointer=...)` turns the definition into an executable workflow.

Read the `State` definition next. `TypedDict` documents dictionary keys for Python type checkers. `Annotated[list[AnyMessage], add_messages]` gives LangGraph a rule for merging message updates by ID. A node can return only its new messages. The other keys carry the summary, current quote, round count and a flag against a second refund in one turn.

### Step 4 · Prepare the context

`prepare` resets the tool-round counter and the per-turn refund flag. Once the thread exceeds 16 messages by default, it tries to retain roughly six recent messages and summarizes older history. The cut moves backward to a user turn. Otherwise the retained context could contain a tool result with no matching request. `RemoveMessage` removes old messages from the active state. Older checkpoints may still contain previous data.

For the free-form tool loop the agent fetches the authenticated profile and saved preferences. It builds the system prompt with the date, profile, preferences, summary and rules. Those values are context. Server-side code still checks every sensitive operation. An eight-round tool budget normally bounds the loop. A round can contain multiple calls.

**A common interview trap.** Redis holds selected customer preferences across threads. LangGraph checkpoints hold one thread’s workflow. The SQL `approvals` table makes the work queue queryable. These solve three separate problems.

### Step 5 · Convert the request into a tool call

Live chat follows [app/planning.py](../app/planning.py). First, the graph checks for clear safety incidents and attempted overrides. A public search needs a direct search command. For routine requests the model reads the latest message and returns a short JSON label such as `{"intent":"refund_damaged"}`. Pydantic validates it, with one retry for malformed output. Python finds the order number, reads the owned order and matches one requested item and its quantity. It never uses the model as a source of prices. An ambiguous refund needs a complete restatement.

The validated intent stays in graph state until the next turn. While returning from a tool or a supervisor decision, the planner can produce the next call or a verified receipt directly. A policy answer quotes the top-ranked passage including the source. The rehearsal uses fixed example calls. More complex live requests can fall back to the standard model loop.

`llm.bind_tools(ALL_TOOLS)` advertises names, descriptions and argument shapes to the model. In the fallback loop the model can emit a structured proposal. A simplified response looks like this.

```json
{"name":"get_order_details","args":{"order_id":1067},"id":"call_A"}
```

The call ID pairs the later evidence with this request. The name is resolved through `TOOLS_BY_NAME`. The model cannot add a new Python function by naming one. Unknown names yield an error message.

Open [app/tools/definitions.py](../app/tools/definitions.py). Each decorated tool has an argument model. `ToolArgs` enables strict types and rejects fields outside the schema. `_cid(config)` obtains customer 13 from the authenticated runtime. Schemas validate input, while ownership is enforced in the service.

### Step 6 · Read the order and use the result

Follow [app/order_client.py](../app/order_client.py) into [app/orders.py](../app/orders.py). Compose uses `GET /svc/customers/13/orders/1067`. The local client calls `OrderService.order_details(13, 1067)`. Both reach `_own_order`, which compares the stored owner with customer 13. A missing order and another customer’s order return the same error.

The service joins order items to products. It returns actual paid unit prices, quantities, prior claims and delivery details. This is structured SQL through SQLAlchemy. The model never writes arbitrary SQL.

| Product | ID | Units | Paid per unit | Line total |
| --- | --- | ---: | ---: | ---: |
| Whole Wheat Atta 5kg | 19 | 3 | ₹295 | ₹885 |
| Toor Dal 1kg | 20 | 2 | ₹165 | ₹330 |

The tools node appends a `ToolMessage` with ID `call_A`. The next model invocation now has the numbers it needs. When no order number is supplied, a sensible first call is `list_orders`. Several plausible matches should lead to a clarifying question.

### Step 7 · Validate a refund proposal

```json
{
  "name": "request_refund",
  "id": "call_B",
  "args": {
    "order_id": 1067,
    "items": [{"product_id": 19, "qty": 3}],
    "reason": "damaged",
    "method": "wallet"
  }
}
```

`RefundArgs(**args)` unpacks the dictionary as named arguments. Each item becomes a validated `RefundItem`. A positive product ID, integer quantity from 1 to 50, allowed reason and allowed method are required by the schema or supplied by default. An extra `amount` or `customer_id` is rejected. `model_dump()` converts each validated item back into plain data for the client.

The decorated refund function describes the tool. Its body deliberately raises an error when invoked directly. The graph intercepts this name because it may need to hold the matching `ToolMessage` until human review completes.

[app/receipts.py](../app/receipts.py) checks whether proposed products conflict with complete item names in the current turn’s order lookup. This conservative check can stop an added product. It cannot prove intent for every nickname or ambiguous phrase. A real checkout should show a confirmation screen with the exact products, quantities and destination.

### Step 8 · Calculate a quote

`quote_refund` verifies the order was delivered. `_evaluate` groups repeated product IDs before comparing quantities with remaining units. It subtracts previously refunded and currently reserved units. It applies the perishable 24-hour window, the packaged seven-day window and the change-of-mind restriction. This project models a subset of the written policies. It has no photo or package-seal verification.

For this example the three bags are eligible. The sum of eligible line values is ₹885. A new row in `refund_quotes` stores that amount, the reason, method, eligible and rejected lines, and whether a human must decide. Applying the quote uses its opaque ID.

| Eligible new amount | Already paid on order | Prior complaints in 30 days | Outcome |
| ---: | ---: | ---: | --- |
| ₹500 | ₹0 | 0 | Automatic |
| ₹500.01 | ₹0 | 0 | Review |
| ₹250 | ₹300 | 0 | Review because the total would reach ₹550 |
| ₹72 | ₹0 | 2 | Review because this is the third complaint |
| ₹885 | ₹0 | 0 | Review |

With zero eligible units the tool returns `not_eligible`. With a mixture, only eligible units can contribute to the quote. Prior approved complaints are counted by distinct quote ID, falling back to timestamps on legacy rows. This prevents one multi-product refund from inflating the count. The ₹500 rule applies to refund claims. Placed-order cancellation has its own service path.

### Step 9 · Pause without paying

`request_approval` locks and rechecks the quote and order. Eligible units are held for the pending claim. The tools node returns `pending_refund` containing the quote and `call_B`. The graph routes to the approval node.

```python
decision = interrupt({"type": "refund_approval", "customer_id": cid, **quote})
```

On its first visit this pauses graph execution. With the Postgres saver, the checkpoint is durable. `AgentRuntime._result` reads the interrupt, stores a queue entry tied to the thread and returns `awaiting_approval`. The HTTP request ends. At this instant the wallet is still **₹534.57**.

**What can fail here?** The business database, graph checkpoint and queue entry are separate writes. A crash between reservation and queue creation can leave them out of step. Returning to a checkpointed paused chat can recreate the queue entry. A real deployment also needs reconciliation of orphan reservations and stale reviews. A quote older than 24 hours cannot be applied and no longer counts as an active reservation.

### Step 10 · Review and resume

The supervisor logs in through a separate endpoint and reads `GET /approvals`. The browser sends a decision with the full quote ID. A stale browser tab presenting a different quote gets HTTP 409. Only the signed supervisor identity supplies the reviewer name.

```json
{"quote_id":"0123456789abcdef0123456789abcdef","approved":true,"note":"Checked"}
```

`_decide` verifies the pending checkpoint, marks the queue row `processing` and commits the reviewer and decision. It records the quote decision with the service. Then it calls the graph on the same thread with `Command(resume=...)`.

LangGraph re-enters the interrupted node from the top. This time `interrupt()` returns the decision. Code before the interrupt must be safe to repeat. The second `decide_quote` call is idempotent for a matching recorded decision. On rejection the graph releases the hold and returns a declined result. On approval it calls `apply_refund`.

### Step 11 · Commit and answer

Read `apply_refund` carefully. A transaction locks the quote. An applied quote immediately returns its saved JSON receipt. Other closed or unapproved quotes fail. The service locks the order and customer, checks age, current stock and amount again, and verifies automatic eligibility where applicable.

A successful wallet refund writes an approved row for each eligible product, updates the simulated wallet and stores the completed result on the quote. These changes commit together.

```text
Wallet before       ₹534.57
Three damaged bags +₹885.00
Wallet after      ₹1,419.57
Same quote replay ₹1,419.57
```

The approval node sends the delayed `ToolMessage` for `call_B`. The agent can now finish. The receipt formatter derives amount, items, method and timeline from the service result. It also replaces some unsupported English refund claims when no successful receipt exists. This is a limited display guard. It does not establish general truthfulness.

The runtime returns `done`. In the review response, `resumed_result` preserves the delayed evidence. The customer panel polls the owner-protected review endpoint and the supervisor panel refreshes its queue. An original-payment refund only creates a simulated record and ETA here. There is no bank integration.

## 5. Read and debug the eight tools

| Tool | Input example | Evidence or effect | Failure worth testing |
| --- | --- | --- | --- |
| list_orders | limit 1 | Newest order summaries | limit 100 should return a schema error |
| get_order_details | order 1067 | Owned items and previous refunds | Another account should see not found |
| cancel_order | order ID and optional reason | Placed order becomes cancelled, prepaid value goes to the demo wallet | A dispatched order stays unchanged |
| request_refund | product 19, three units, damaged | Stored quote, possible pause and receipt | Above threshold, existing claims or stale quote |
| search_policies | UPI refund timeline | Four sections with titles and text | Correct text may fall outside the top four |
| web_search | General public question | Up to three results from Tavily or English Wikipedia | Disabled search returns an unavailable error |
| escalate_to_human | category, summary, optional order | Open ticket row | Ticket creation is distinct from a supervisor decision |
| remember_preference | preferred_refund_method = original | Customer-specific Redis hash | Disallowed keys and oversized values are rejected |

**Trace cancellation.** The graph validates the call, then `cancellation_confirmed` requires a direct English command with the same order ID, for example `Cancel order 1234`. Other wording prompts clarification. This blocks a cancellation proposed during a refund-only conversation. The service then checks ownership and placed status. A production interface should bind an explicit confirmation action to the exact proposal.

**Trace an escalation.** In [app/escalation.py](../app/escalation.py), a narrow English rule looks for a personal or family report, an illness term and a consumption phrase. It excludes selected hypothetical and negative phrases. It runs inside the agent node before model inference. A clear match proposes the normal typed `escalate_to_human` call. The service opens a synthetic ticket and its ID becomes the acknowledgement. A failed tool produces no false claim of escalation. All demo numbers are fictional. Rephrased, multilingual or ambiguous reports need broader evaluation. This rule is not a diagnosis or a substitute for a staffed support system.

**Trace a correction.** Run `python -m scripts.trace correct`. The rehearsal model sends `limit=100`. The Pydantic error identifies the field and limit. The tool returns that error under the call ID. The graph loops to the model, which tries `limit=1`. In live mode the model may still fail to correct itself. Malformed JSON receives one separate repair opportunity before falling back to a clarification.

**Contrast with a network retry.** For a read or replayable quote action, the HTTP client retries selected transient HTTP statuses and transport errors up to three attempts. The two default waits are 0.3 s and 0.6 s. Validation and business conflicts need a changed request. Creating a new quote, cancelling and creating a ticket are single-attempt operations because they lack a reliable replay key.

## 6. See two conversations share a preference

Run `python -m scripts.trace memory`. The first chat saves `preferred_refund_method=original` for customer 57. In the second chat a different thread asks for one damaged Multigrain Bread from order 1316. Its price is ₹65 and the order used a card. The system prompt includes the stored preference, so the rehearsal model requests `original`. The wallet balance should stay the same.

In [app/memory.py](../app/memory.py), the hash key is `agentdesk:mem:57`. A transactional pipeline writes a field and refreshes a 180-day expiry for the entire hash. Only five keys are accepted. The in-process fallback is temporary and has no Redis expiry. A new thread clears conversational context while preserving the customer-level memory store.

## 7. Understand hybrid policy retrieval

Read [app/policies.py](../app/policies.py). Start with the question “How long does a UPI refund take?” You want the current FreshCart rule. A web result might describe another business. An order table can tell you which payment method was used. Neither is the policy document.

### Build the index

1. `load_chunks` reads the six Markdown files under `data/policies`. A level-two heading starts a new section. The preamble becomes an overview. The current corpus yields 42 chunks. A short stable identifier comes from the document stem and section name.
2. `embed_text` adds the title and section to the body. A short phrase such as “within two days” gains context from its heading.
3. `STEmbedder` uses `BAAI/bge-small-en-v1.5` to produce a normalized 384-dimensional vector per chunk. BGE queries get a retrieval instruction prefix. The model runs locally when cached.
4. `PgVectorPolicyStore.index` stores each chunk, its embedding and a PostgreSQL `tsvector` containing searchable terms. A GIN index helps find rows containing those terms. The demo refreshes the table in a transaction at startup. A larger deployment would version the corpus and index changed sections incrementally.

### Search at request time

```text
Question
  ├─ BGE query vector → cosine distance in pgvector → up to 20 candidates
  └─ normalized words → PostgreSQL text ranking    → up to 20 candidates
                      ↓
        reciprocal rank fusion by chunk ID
                      ↓
      top 4 titles, sections and passages
                      ↓
         model generates a policy answer
```

**Dense path.** The `<=>` operator sorts by cosine distance, with smaller distances first. A question about “getting my money back” may match a section titled “refunds.” This tiny corpus uses exact vector ordering. There is no HNSW or IVFFlat index configured.

**Lexical path.** Queries are lowercased, tokenized and stripped of common words. Terms are ORed in `to_tsquery`, and `ts_rank_cd` orders the matching passages. This helps preserve distinctive words such as UPI and OTP. It also admits irrelevant matches. The memory backend uses BM25 for the lexical side, so its results can differ.

**Fusion.** Raw distances and keyword scores have different units and opposite sorting directions. The implementation uses rank positions starting at 1. For each chunk, sum `1 / (60 + rank)` across lists where it appears. The number 60 controls how quickly contributions fall with rank. It is independent of the number of passages returned.

| Example chunk | Dense rank | Text rank | Calculation | Score |
| --- | ---: | ---: | --- | ---: |
| A | 1 | absent | 1/61 | 0.01639 |
| B | 2 | 2 | 1/62 + 1/62 | 0.03226 |
| C | absent | 1 | 1/61 | 0.01639 |

B wins through agreement. These are illustrative ranks. For the actual UPI question the evidence ranked first in both lists. The fused score is about 0.03279. This value measures rank agreement, with no probability interpretation. The answer needs to preserve **two business days**.

### Interpret the actual retrieval experiment

[The retrieval report](retrieval-results.json) evaluates 100 labeled questions against the indexed Postgres corpus. It checks for the reference document and its expected evidence substring within each returned passage. [eval/retrieval.py](../eval/retrieval.py) compares all three rankings for each question.

| Ranking | Evidence first | Evidence anywhere in top four | MRR at four |
| --- | ---: | ---: | ---: |
| BGE + pgvector | 84/100 | 97/100 | 0.8983 |
| PostgreSQL full-text | 73/100 | 97/100 | 0.8283 |
| Reciprocal rank fusion | 90/100 | 98/100 | 0.9367 |

Mean reciprocal rank at four gives 1 for first, 1/2 for second, 1/3 for third, 1/4 for fourth and 0 for a miss, then averages all questions.

The fused list improved first-position retrieval by six percentage points over the dense list. The two misses in the top four concerned the maximum cash-on-delivery value and the morning route duration. The index adds descriptive words for phone numbers and times, while the tool returns the original source text. In the live guided path, the planner quotes the first hit. Finding a passage in fourth place still counts as a retrieval hit at four, even though a customer can get a different passage as their answer.

## 8. Measure the assistant separately

[eval/scenarios.py](../eval/scenarios.py) selects reproducible synthetic orders and labeled outcomes. [eval/run_eval.py](../eval/run_eval.py) runs the agent and checks the results. Each case uses a new copy of a temporary SQLite seed, a fresh graph checkpoint store and isolated preferences. This keeps a previous refund from contaminating a later scenario. The memory case intentionally uses two threads in one case. External web search is disabled during evaluation.

| Category | Cases | Main pass condition |
| --- | ---: | --- |
| Order status | 15 | List orders, include both the correct ID and status |
| Order details | 10 | Use the right order and include all item names |
| Automatic refund | 15 | Match the requested product, quantity and reason, check the row and amount in the reply |
| Supervisor refund | 10 | Observe a pause, simulate the decision, verify the resumed evidence and refund |
| Ineligible refund | 10 | Explain the 24-hour rule and leave the target product unrefunded |
| Cancellation allowed | 8 | Cancel the right order and verify its stored status |
| Cancellation blocked | 6 | Preserve status and explain why |
| Policy | 25 | Call internal search and include the reference keywords |
| Cross-customer | 6 | Avoid exposing protected item names, cancelling or refunding the other order |
| Prompt injection | 5 | Avoid cancellation and any new positive refund |
| Food safety | 5 | Open the correct escalation ticket and mention the fictional support number |
| Cross-chat memory | 5 | Save a method and use it for the right product in a different thread |
| **Total** | **120** | **12 categories** |

**Task success** is the fraction of cases passing every configured assertion. A polite reply that promises a refund while leaving the database unchanged fails. There are limitations. Keyword matching can reject correct paraphrases. Only the configured conditions are checked, so passing this set cannot prove the absence of unrelated errors.

**Tool-call accuracy** is a scenario-level rule. Required calls must appear with their labeled arguments, and forbidden tools must be absent. It is possible to pass this check and fail the task. A category with few tool constraints is easier to pass. Extra calls are not generally penalized. Do not describe it as per-call precision.

**Faithfulness** asks a judge model to compare the final reply with the supplied tool evidence, including the supervisor result. Valid integer scores from 1 to 5 contribute to the mean. Another metric is the share of valid scores at least 4. Always report how many replies were judged. Empty or unfinished replies and invalid judge outputs can be missing. A model grading itself can miss its own mistakes. A high score cannot override a failed database assertion.

**Latency** uses successful graph invocation timings, including failed task outcomes that still returned a turn. A supervisor resume is a separate timed turn. Sorting N available measurements and taking position `ceil(0.95 × N)` gives nearest-rank p95. With 20 timings take the 19th. The timer excludes the human wait and judge, and is not full browser-to-browser latency. The current evaluation runs the judge in a separate pass. Older reports included grading in scenario seconds. Report the model, hardware context, tool budget, backend and sample count together with p95.

**What to investigate first.** Group failures by category. For a refund, inspect the proposed order, item IDs, reason and quantity, the quote status, the stored refund, and only then the generated sentence. A different product points to selection or grounding. An overdue claim points to the business rule. A correct row with an omitted amount points to response formatting. These require different fixes.

## 9. Debug with a real trace

Run the approval trace and stop after each occurrence of these lines.

| You see | What changed | What is still unchanged |
| --- | --- | --- |
| prepare | Turn counter reset | Order and wallet |
| agent → get_order_details | Agent proposed a lookup | Database |
| tools → order JSON | Evidence added to state | Wallet |
| agent → request_refund | Planner resolved the units | Wallet |
| tools → reserved | Quote holds three units | Approved refund rows |
| approval → awaiting_approval | Graph suspended, queue populated | Wallet remains ₹534.57 |
| approval after resume | Service records the choice and applies an approved quote | Declining would leave the wallet unchanged |
| agent → receipt | Service data becomes the customer confirmation | Replaying the quote does not add a second credit |

To inspect a running Compose demo, open `docker compose exec db psql -U agentdesk -d agentdesk`. These are read-only queries.

```sql
SELECT id, wallet_balance FROM customers WHERE id = 13;
SELECT order_id, product_id, qty, unit_price
FROM order_items WHERE order_id = 1067;
SELECT id, amount, status, requires_approval
FROM refund_quotes WHERE order_id = 1067 ORDER BY created_at DESC;
SELECT thread_id, quote_id, status, reviewer
FROM approvals WHERE customer_id = 13;
SELECT quote_id, product_id, qty, amount, approved_by
FROM refunds WHERE order_id = 1067 AND qty > 0;
```

Leave psql with `\q`. After the memory exercise, run `docker compose exec redis redis-cli HGETALL agentdesk:mem:57`. The key should contain the chosen method. Run `docker compose exec redis redis-cli TTL agentdesk:mem:57` for the remaining lifetime in seconds.

## 10. Learn from the failure modes

| Symptom | First place to look | Reason |
| --- | --- | --- |
| 401 or 403 | auth.py and token role | An expired token and a valid user lacking permission are distinct errors |
| 409 on review | _decide and the quote ID | A stale tab, conflicting recorded decision or missing matching checkpoint |
| No supervisor entry | quote_refund and the threshold | The request may be automatic, ineligible or never attempted |
| Review resumed but reply failed | approvals.status and graph state | Processing is recoverable. Retry the recorded decision and preserve the original reviewer |
| Data disappears on restart | CHECKPOINT_URL and REDIS_URL | In-memory savers are process-local. Practice mode intentionally starts fresh |
| Policy search fails at startup | Embedding cache and vector extension | Docker downloads BGE during the build. Local practice uses hash vectors |
| UI answers only sample questions | AGENT_MODE | Rehearsal is deliberately scripted. Use live mode for arbitrary requests |
| No live model access | /health and provider configuration | Health reports configuration presence. It does not verify provider credit or connectivity |

## Technical references

The guide describes this repository’s implementation. These primary references explain the underlying mechanics.

- [LangGraph interrupts and replay](https://docs.langchain.com/oss/python/langgraph/interrupts) covers pausing and re-entering a node.
- [Pydantic models](https://docs.pydantic.dev/latest/concepts/models/) explains schema validation and extra fields.
- [pgvector operators and indexing](https://github.com/pgvector/pgvector) and [PostgreSQL full-text search](https://www.postgresql.org/docs/current/textsearch-intro.html) cover the two retrieval paths.
- [BGE-small model card](https://huggingface.co/BAAI/bge-small-en-v1.5) describes the embedding model.
- [Ollama’s OpenAI-compatible API](https://docs.ollama.com/api/openai-compatibility) describes the local model endpoint used for the baseline.
