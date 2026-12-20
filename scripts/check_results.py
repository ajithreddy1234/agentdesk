"""Audit a completed evaluation report without running the models again."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median


def audit(report):
    rows = report["details"]
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows) or len(rows) != 120 or report["scenarios"] != len(rows):
        raise ValueError("Expected 120 distinct scenario IDs")
    categories = Counter(row["category"] for row in rows)
    successes = Counter(row["category"] for row in rows if row["success"])
    if len(categories) != 12 or any(row["success"] != (not row["fails"]) for row in rows):
        raise ValueError("Incomplete category coverage or inconsistent failures")
    times = sorted(t for r in rows for t in r["turn_latency_s"])
    scores = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
    if not times or any(t < 0 or not math.isfinite(t) for t in times):
        raise ValueError("Invalid timing data")
    if any(type(score) is not int or not 1 <= score <= 5 for score in scores):
        raise ValueError("Invalid judge score")
    expected = {
        "task_success": round(sum(successes.values()) / len(rows), 3),
        "tool_call_accuracy": round(mean(int(r["tool_ok"]) for r in rows), 3),
        "judged": len(scores),
        "faithfulness_mean": round(mean(scores), 2) if scores else None,
        "faithfulness_ge4": round(mean(int(s >= 4) for s in scores), 3) if scores else None,
        "timed_turns": len(times),
        "p50_turn_latency_s": round(median(times), 3),
        "p95_turn_latency_s": round(times[math.ceil(len(times)*0.95)-1], 3),
        "by_category": {k: f"{successes[k]}/{v}" for k, v in categories.items()},
        "avg_tokens_per_scenario": round(mean(r["tokens"] for r in rows)),
    }
    if "actor_calls" in report:
        expected.update(actor_calls=sum(r["actor_calls"] for r in rows),
                        scenarios_with_model_usage=sum(r["actor_calls"] > 0 for r in rows))
    for name, value in expected.items():
        if report[name] != value:
            raise ValueError(f"Inconsistent {name}, recomputed {value!r}")
    print(f"{sum(successes.values())}/120 task successes, {sum(r['tool_ok'] for r in rows)}/120 tool checks, "
          f"{len(scores)} judge scores, {len(times)} timings, p95 {expected['p95_turn_latency_s']} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", default=Path("docs/release-results.json"))
    args = parser.parse_args()
    audit(json.loads(args.report.read_text()))
