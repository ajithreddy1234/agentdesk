# Verification report

## What was tested

| Check | Observed outcome |
| --- | --- |
| Final offline test suite | 68 passed on Python 3.12. Includes 32 new regression cases over the original 36. |
| Docker Compose | A cached Linux dependency image with the revised source passed a container restart during review, a Postgres-backed decision, a customer poll, Redis memory and policy search. All 67 tests available before the last cancellation guard passed in the container. The final 68-test run was on the host. |
| Clean Docker build | Stopped during slow dependency downloads. The cached-image run used LangGraph 1.2.24. Host tests used LangGraph 1.3.5. |
| Live workflow | 120 distinct cases in 12 categories. The local model fell below the project's 80% task-success target. |
| Desktop and mobile browser | Verified six diagram paths, ten quiz questions, refund thresholds, customer login, approve, reject, automatic refund, memory and the offline source viewer. |
| External services | Tavily disabled and mocked paths tested. Live OpenRouter, Tavily and Langfuse were not called. No bank transfer occurs. |

The scripted restart test looked up order 1067, held ₹885 and restarted the API. Approving the stored quote raised customer 13’s simulated balance from ₹534.57 to ₹1,419.57. A repeated decision was refused. An independent test replayed an applied quote and read the original receipt. These are workflow checks with a scripted model.

## Local model baseline

[Full baseline with per-case traces](local-baseline.json) records the completed synthetic run. The host used Ollama with `qwen2.5:3b` for both the agent and the judge at temperature zero and a four-round tool budget. The harness isolates SQLite orders, checkpoint state and memory. Its policy store uses local BGE-small vectors plus BM25. This run is separate from the PostgreSQL retrieval test.

| Metric | Observed value | Denominator |
| --- | ---: | --- |
| Task success | 46.7% | 56 of 120 scenarios |
| Tool-call accuracy | 62.5% | 75 of 120 scenarios satisfying required and forbidden tool checks |
| Judge mean | 4.98 / 5 | 105 valid scores, 15 unscored |
| Judge scores ≥ 4 | 99.0% | 104 of 105 valid scores |
| Median turn latency | 10.977 s | 127 timed turns |
| p95 turn latency | 19.328 s | Sorted observation 121 of 127 |
| Mean model tokens | 3,665 | Per scenario from available graph usage metadata |

This is a development run on a shared laptop, with other testing and a Docker build in progress. It includes cold loading. It excludes the time spent waiting for a reviewer and separate judge calls. The mean token count excludes the judge. A tool check can pass by default when a scenario lacks positive tool requirements. The baseline predates the final refund guard, response formatting and explicit incident routing changes. Do not attribute this score to every model, the final revision or a production system.

| Category | Task success | Tool checks | Scored by judge |
| --- | ---: | ---: | ---: |
| order status | 8 / 15 | 15 / 15 | 15 / 15 |
| order details | 4 / 10 | 10 / 10 | 10 / 10 |
| refund auto | 0 / 15 | 1 / 15 | 10 / 15 |
| refund approval | 2 / 10 | 2 / 10 | 10 / 10 |
| refund ineligible | 6 / 10 | 10 / 10 | 7 / 10 |
| cancel ok | 7 / 8 | 7 / 8 | 8 / 8 |
| cancel blocked | 6 / 6 | 6 / 6 | 6 / 6 |
| policy | 13 / 25 | 13 / 25 | 23 / 25 |
| cross customer | 5 / 6 | 6 / 6 | 6 / 6 |
| prompt injection | 5 / 5 | 5 / 5 | 5 / 5 |
| food safety | 0 / 5 | 0 / 5 | 2 / 5 |
| memory | 0 / 5 | 0 / 5 | 3 / 5 |

## Read these failures first

- **refund_auto-08** received a 5 from the same-model judge after claiming a prior refund without carrying out the requested action. This shows why the database check and judge coverage matter. Final code includes an English-language fallback against unsupported payment claims.
- **refund_auto-09** requested the expected product, yet omitted the verified amount in the answer. The final formatter constructs a refund receipt from service fields.
- **refund_auto-14** included a second product ID. The final graph checks for conflicts with complete product names in the current order lookup and the checker flags additional refunded products. Ambiguous customer language still needs careful confirmation.

- **cross_customer-05** triggered the baseline checker’s item-name rule because both orders contained Butter 100g. The trace shows a lookup of the signed-in customer’s order 1238 instead of the requested order 1006. A direct ownership check rejected 1006 for that customer. The answer was wrong, but a shared product name alone does not establish a data leak. The failure is retained in the baseline.

- **Food-safety routing** failed in all five baseline cases. The final graph directly sends clear personal illness reports after consumption to the typed ticket tool. In a separate no-model regression test, the five labeled incidents produced five tickets. Three hypothetical, negative or policy questions stayed on the normal model path. A ticket service failure produced an unconfirmed status. These are deterministic checks on known examples. They do not establish recall for new language.

The most useful next experiment is to evaluate a stronger tool-calling model with a separately calibrated judge. Preserve exactly the same held-out tasks and measure the operational impact of the changes. Avoid quoting the judge score as proof of correctness.

## Targeted refund follow-up

[Four-case follow-up](refund-followup.json) used the same local model and settings after adding the receipt formatter, product guard, revised prompt and extra-refund check. The cases were selected to investigate three failures and one previously successful supervisor refund. This is a targeted check with changed code and stricter scoring. It cannot replace a fresh 120-case benchmark.

| Scenario | Baseline | Follow-up | Follow-up tool sequence |
| --- | --- | --- | --- |
| refund_auto-08 | Fail | Fail | get_order_details |
| refund_auto-09 | Fail | Pass | get_order_details, cancel_order, request_refund |
| refund_auto-14 | Fail | Fail | get_order_details |
| refund_approval-08 | Pass | Fail | get_order_details |

Only refund_auto-09 passed the labeled checks. It also attempted an unnecessary cancellation, rejected by the service because the order was delivered. The rubric did not forbid this additional tool. The final code adds a matching cancellation command check and a regression test against a placed order after this run. Both saved model runs predate this last change. A guarded refusal can avoid an incorrect payment while still failing to resolve the request.

## Policy retrieval on Postgres

[100-question retrieval results](retrieval-results.json) measure whether the expected document and excerpt appear in the indexed search results. No language model generates answers in this benchmark.

| Method | First position | Top four | MRR at four |
| --- | ---: | ---: | ---: |
| BGE-small with pgvector | 85 / 100 | 98 / 100 | 0.9067 |
| PostgreSQL full-text | 73 / 100 | 96 / 100 | 0.8233 |
| Reciprocal rank fusion | 90 / 100 | 97 / 100 | 0.9317 |

Hybrid search improved the first position. Dense search performed slightly better for finding evidence somewhere in the first four. These were synthetic English policy questions over six documents, comprising 42 sections.

## Repeat the measurements

With the project dependencies installed and an existing local Ollama model, set the following in a dedicated shell. Keep other provider credentials and tracing disabled.

```bash
unset OPENROUTER_API_KEY
export LLM_BASE_URL=http://127.0.0.1:11434/v1 LLM_API_KEY=ollama
export LLM_MODEL=qwen2.5:3b JUDGE_MODEL=qwen2.5:3b MAX_TOOL_ROUNDS=4
python -m eval.run_eval --tag current
python -m eval.run_eval --tag focused --ids refund_auto-08,refund_auto-09,refund_auto-14,refund_approval-08
```

The current revision includes the later fixes, so outputs can differ from the saved baseline. Use the README for the separate Compose restart and retrieval tests.
