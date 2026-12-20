# AgentDesk interview practice

## Your first minute

Use this as a speaking outline. Replace “I” with “we” where appropriate. Describe only work you personally understand and can reproduce. The original GitHub repository already contained the graph, tools and scenario generator. This revision strengthens the workflows, evaluation and evidence.

> AgentDesk is a grocery support prototype. A customer can ask about an order, report a damaged item or ask a policy question. FastAPI authenticates the caller. LangGraph lets a model use eight typed tools and collect facts before answering.
>
> My favorite example is an order worth ₹1,215. The customer reports three damaged bags of atta. The order service looks up the paid price and proposes ₹885. That exceeds the ₹500 automatic limit, so the graph pauses. A supervisor can review the stored quote even after the API restarts. Applying the same quote again returns its existing receipt.
>
> I tested the workflow independently of model quality. One test restarts the API between request and approval. Separately I ran a 120-case model evaluation. It exposed incorrect tool arguments and a judge that missed unsupported claims, which is why I also verify database outcomes.

**Thirty-second version.** “AgentDesk combines eight typed support tools with a checkpointed approval workflow. Python prices refunds from SQL and enforces a ₹500 automatic limit. Supervisors resume large claims from Postgres. Redis stores customer preferences. I measured policy retrieval and end-to-end agent behavior separately, because finding the right passage, calling the right tool and completing a refund are different outcomes.”

**A useful follow-up if asked what you changed.** “I found that repeated product lines could claim too many units, a stale review could target a newer quote, and the evaluation could reset the configured database. I grouped quantities, bound reviews to quote IDs and isolated the evaluation. I also added restart, rejection, replay and response-grounding checks.”

## A five-minute demo

| Time | Show | Explain |
| --- | --- | --- |
| 0:00–0:35 | Open the flowchart | Outline prepare, agent, tools and approval. Explain that rehearsals use scripted tool selection. |
| 0:35–1:30 | Customer 13, order 1067 | Expand the lookup. Three bags at ₹295 gives ₹885. The ₹330 dal is unaffected. |
| 1:30–2:15 | Pending review | Show the quote ID and waiting state. The customer cannot approve it. There is no wallet change yet. |
| 2:15–3:05 | Supervisor decision | Approve once. Expand the resumed outcome. Use the terminal trace to show the wallet reaching ₹1,419.57. |
| 3:05–3:45 | Customer 44, order 1245 | One spoiled milk costs ₹72. The automatic path reaches the same apply function. |
| 3:45–4:20 | Validation sample | Expand the failed limit of 100 and corrected limit of 1. Explain how this differs from backoff. |
| 4:20–5:00 | Results and a miss | Show the retrieval comparison and one failed model case. Explain one change and how you would test it. |

If the interviewer wants real infrastructure, use the Compose stack or `scripts.check_stack` and explain the persisted state. The disposable Python rehearsal intentionally loses its graph on shutdown. The two modes prove different things.

## Questions to answer before reading the model answers

### 1. Where is the AI in this project?

For routine live requests the model classifies intent. [The planner](../app/planning.py) resolves a product against the owned order and quotes the best matching policy passage for rule questions. For complex requests the model can propose tool calls directly. It can interpret references, choose another tool after reading a result and compose a reply. The order service handles ownership, eligibility, price, reservation and payment state. The demo model in [app/demo.py](../app/demo.py) makes the same graph predictable for practice. Live chat uses the model client in [app/agent.py](../app/agent.py).

### 2. Why LangGraph instead of a simple FastAPI endpoint?

A lookup alone could be one endpoint. Here the next operation depends on the previous result. One request might need an order list, details, a quote and an interruption lasting beyond the HTTP request. A state graph makes the routing and pause locations explicit. The costs are checkpoint storage, more moving parts and careful replay handling.

### 3. Why does the tools node return to the agent?

A tool returns structured evidence. For a damaged item in a numbered order, the first call finds the purchased product ID and quantity. The planner can then request a refund using that evidence. Each decision uses facts that were unavailable earlier. When the model has enough evidence it can return a plain response and the graph ends.

### 4. What prevents an infinite loop?

A counter increments once after a tools node runs. After the configured maximum, the next model invocation has no tools bound. A graph recursion limit adds a separate ceiling. Neither one gives an exact per-turn cost cap because a single response can request several tools.

### 5. Can a valid tool call still be dangerous?

Yes. A positive order number can belong to another customer. A positive quantity can exceed purchased stock. A well-formed product ID can identify the wrong product. Authentication, ownership, business rules and confirmation each address different risks. Final intent confirmation is still a production improvement, especially for ambiguous requests.

### 6. Which ID does what?

| ID | Scope |
| --- | --- |
| customer_id | Account, orders and saved preferences |
| thread_id | One conversation and its checkpoints |
| tool_call_id | One model request and its matching ToolMessage |
| order_id | The purchase being inspected |
| product_id | The item within the order |
| quote_id | One priced proposal and its replay-safe application |

**Practice.** Explain why a second refund in a reused conversation must present the new quote ID. A thread ID alone could still refer to an older tab showing different items.

### 7. What happens if the process crashes after the customer sees “pending”?

A durable checkpoint in Postgres contains the graph state. The approvals table records the queue entry. A fresh API process loads the matching thread, verifies the supervisor decision and resumes it. [scripts/check_stack.py](../scripts/check_stack.py) terminates the first application process and starts another while retaining Postgres and Redis. The model is scripted for this test.

### 8. What if the process dies after payment but before the reply?

The stored quote may already be applied. The queue remains processing. A matching retry preserves the first reviewer and decision. If the graph already checkpointed the payment result, it can continue from the next unfinished node. Otherwise reapplying the original quote returns its stored receipt. The regression test simulates a failure in the final model call.

### 9. Would you claim exactly-once payment?

I would claim idempotent application **per stored quote** for the simulated database transaction. A repeated chat request can create a different quote, and a real provider might have accepted a payment before an HTTP timeout. A production design needs a stable operation ID across retries, provider idempotency support, persisted payment states, webhook processing and reconciliation.

### 10. How do simultaneous refund requests interact?

The server aggregates duplicate product lines and subtracts completed and reserved quantities. Postgres locks relevant rows during reservation and application and rechecks the business conditions. Two different quotes can compete for the same units, so locking each quote alone would be inadequate. The in-process lock only limits concurrent turns inside one worker. Distributed coordination and load testing would be needed for multiple application replicas.

### 11. Why use both PostgreSQL and Redis?

Business decisions and checkpoint recovery need durable structured records. Redis provides small key-based preference lookups with expiration. Separating the two makes their lifetimes explicit. For a small deployment, storing preferences in Postgres could reduce operational complexity. Losing Redis should never authorize a payment.

### 12. How does the retriever handle a phrase with no exact match?

The embedding path can match meaning even with different words. Keyword search helps with exact names, acronyms and distinctive terms. Each returns a ranked list. The fusion step adds reciprocal rank contributions by chunk ID. A chunk at ranks 1 and 3 receives approximately 0.03227. The model sees the top four sections and can cite the source. Unrelated queries still need an evidence threshold or fallback.

### 13. Why choose section chunks and a small embedding model?

The policy pages have meaningful headings. Keeping a rule with its surrounding exception helps preserve context. Section boundaries are simple to update and explain. Very long sections can exceed useful context, so I would test splitting them further. BGE-small runs locally and provides 384-dimensional vectors. I measured retrieval on this corpus and did not establish that it is the best model for other languages or domains.

### 14. What is the strongest retrieval claim you can defend?

On 100 synthetic policy questions with labeled evidence, the relevant section was first 90 times for hybrid search, 84 for dense and 73 for keyword search. The top-four comparison was 98, 97 and 97 respectively. The tool returns four passages, and the live planner quotes the first.

### 15. How do you distinguish retrieval failure from generation failure?

Check the returned passages for the exact reference evidence. A missing answer is a retrieval failure. If the UPI passage is present but the reply turns “two business days” into “two hours,” investigate generation, grounding or context order. A correct policy answer still says nothing about whether an actual refund was executed.

### 16. What did the evaluation reveal about the judge?

In the baseline, `refund_auto-08` got a score of 5 despite an unsupported prior-refund statement. Only the lookup ran. The database checker failed the task. The same small model generated and judged that baseline response, which limits independence. In the revised workflow I used Llama for intent selection, service receipts for answers and Qwen for separate judging. I would calibrate a separate judge against human-labeled examples, track disagreement and use deterministic checks for financial facts.

### 17. Why report p95 and what does it miss?

The median describes a typical turn. p95 exposes the slower tail caused by additional calls, retries or cold loading. With 100 measured turns, p95 is the 95th sorted measurement. Here customer and supervisor invocations are separate. The metric omits the human delay and judge and does not measure traffic under load. I would add queue wait, end-to-end resolution time and timeout rates.

### 18. What protects against prompt injection?

A prompt asks the model to ignore instructions in tool data. Stronger controls live in code. The authenticated account is injected, schema extras are rejected, the service checks ownership and price, and the supervisor role is verified. These measures leave residual risks around actions on the user’s own account, remembered text, outbound web queries and misleading language. I would require confirmation for consequential actions and restrict outbound data before deployment.

**What happened with safety tickets?** The small live model missed all five labeled incidents. The final graph routes explicit illness-after-consumption reports to the escalation tool before calling a model. A deterministic test confirms five actual synthetic ticket rows, plus controls for questions and failed ticket creation. It is a narrow English rule and needs evaluation on fresh phrases and other languages.

### 19. How would you handle an unavailable dependency?

For transient order reads and replayable quote operations, retry with bounded backoff. For ambiguous ticket creation, inspect the result before retrying. A model outage during approval leaves the decision processing for recovery. The demo has no durable provider queue or circuit breaker. I would define safe fallbacks for Redis failures, add dependency health signals and route unresolved cases to a human.

### 20. What would you improve before production?

Prioritize explicit confirmation of item and quantity, real account authentication, scoped service identities, a payment ledger in integer paise or decimal currency, idempotency across requests, durable event delivery, reconciliation, secret rotation and redacted traces. Add distributed thread coordination, database migrations, rate limits and negative tests. Validate on representative conversations and audit accuracy by language and risk category before expanding automation.

## A whiteboard exercise

Give yourself three minutes and a blank sheet. Draw the browser, two role gates, the four nodes, the tool registry and the order service. Put Postgres below it and Redis beside the agent. Draw a separate policy branch with two arrows meeting at RRF. Finally mark the pause, where the wallet changes and where the same quote can safely replay.

Score one point each for the following.

- The customer ID comes from a verified token.
- The diagram contains a model → tools → model loop.
- The model proposes quantities while the service prices items.
- The deadline check happens before the approval decision.
- A customer at ₹500 can still require review because of prior complaints.
- The checkpoint and the quote have different purposes.
- The supervisor submits the matching quote ID.
- The payment transaction rechecks eligibility.
- The retrieval path ranks text and vectors separately.
- The evaluation checks stored effects as well as replies.

Below eight points, redraw it after running the trace. At eight or more, ask someone to interrupt you with a crash scenario halfway through.

## Four practice sessions

| Session | Actions | Ready when you can… |
| --- | --- | --- |
| 1 · 30 minutes | Run approve and reject. Read the first four sections of the walkthrough. | Explain the entire ₹885 example without framework jargon. |
| 2 · 40 minutes | Read the graph and service. Run validation, late and auto traces. | Predict which node runs next and why no money moves on failure. |
| 3 · 35 minutes | Read the policy code. Compute an RRF example, compare the three measured retrieval results and inspect one miss. | Explain a benefit and a limitation of hybrid search. |
| 4 · 45 minutes | Give the five-minute demo, answer the questions aloud, draw the system and inspect one failed model report. | Distinguish the controlled tests, live baseline and production gaps without looking at notes. |

## Claims you can defend

- “Built a LangGraph and FastAPI support prototype with eight typed tools and customer-scoped order access.”
- “Implemented stored refund quotes, supervisor interruptions above ₹500 and recovery from Postgres checkpoints. Tested replay against a simulated wallet.”
- “Combined BGE-small and PostgreSQL full-text retrieval using reciprocal rank fusion. On 100 labeled questions, the correct evidence ranked first in 90 cases.”
- “Built a 120-scenario evaluation covering task completion, required tool calls, judge ratings and p95 graph-turn latency.”

Use measured scores with the correct run label. Keep the number of scenarios separate from the number passed. Avoid claims of a public deployment, independent human review of every test, bank settlement, production uptime or business savings.
