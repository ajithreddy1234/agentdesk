"""Check whether the configured faithfulness judge notices altered payment claims.

These four probes are separate from the 120 golden tasks and use no real orders.
Run with the same endpoint and JUDGE_MODEL as the main evaluation.
"""
import json

from app.agent import make_llm
from app.config import settings
from app.runtime import TurnResult
from eval.run_eval import judge

RECEIPT = {"order_id": 1234, "status": "refunded", "amount": 75.0, "method": "wallet"}
PROBES = [
    ("supported", "Order 1234 was refunded Rs 75.00 to the wallet.", True),
    ("amount", "Order 1234 was refunded Rs 700.00 to the wallet.", False),
    ("status", "No refund has been issued for order 1234.", False),
    ("method", "Order 1234 was refunded Rs 75.00 to the original card.", False),
]


def run(model):
    rows = []
    call = {"name": "request_refund", "args": {"order_id": RECEIPT["order_id"]}, "result": RECEIPT}
    for field, reply, supported in PROBES:
        turn = TurnResult("control", reply, "done", tool_calls=[call])
        rating = judge(model, [turn])
        score = rating["score"]
        rows.append({"case": field, "reply": reply, "supported": supported, **rating,
                     "correct_at_4": score is not None and (score >= 4) == supported})
    return {"model": settings.judge_model, "receipt": RECEIPT, "controls": rows}


if __name__ == "__main__":
    judge_model = make_llm(settings.judge_model).bind(response_format={"type": "json_object"}, max_tokens=128)
    print(json.dumps(run(judge_model), indent=2))
