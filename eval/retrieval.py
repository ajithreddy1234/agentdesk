"""Evaluate evidence retrieval separately from generation on a pre-indexed Postgres table."""
import json
from statistics import mean

from app.config import settings
from app.policies import PgVectorPolicyStore, _rrf
from eval.scenarios import QA


def benchmark(store):
    cases = [json.loads(row) for row in QA.read_text().splitlines() if row.strip()]
    data = []
    for case in cases:
        rows, dense, lexical = store.rankings(case["q"])
        fused = [key for key, _ in _rrf(dense, lexical)]
        ranks = {}
        for name, ranking in [("dense", dense), ("lexical", lexical), ("rrf", fused)]:
            ranks[name] = next((i for i, key in enumerate(ranking[:4], 1)
                                if rows[key].doc == case["doc"]
                                and case["ev"].casefold() in rows[key].text.casefold()), None)
        data.append({"question": case["q"], "evidence": case["ev"], **ranks})
    metrics = {}
    for name in ("dense", "lexical", "rrf"):
        ranks = [item[name] for item in data]
        metrics[name] = {"hit@1": ranks.count(1), "hit@4": len(ranks) - ranks.count(None),
                         "mrr@4": round(mean(1 / r if r else 0 for r in ranks), 4)}
    return {"questions": len(data), "embeddings": settings.embedding_model if settings.embedding_backend != "hash"
            else "hash", "metrics": metrics, "details": data}


if __name__ == "__main__":
    if not settings.database_url.startswith("postgresql"):
        raise SystemExit("Use DATABASE_URL for an indexed pgvector database.")
    print(json.dumps(benchmark(PgVectorPolicyStore()), indent=2))
