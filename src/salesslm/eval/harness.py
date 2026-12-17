"""Run the eval set through an Assistant and write per-question results and a summary."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path
from statistics import mean

from ..assistant import Assistant
from . import metrics


def load_dataset(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round(p / 100 * (len(s) - 1))))
    return s[idx]


def evaluate(assistant: Assistant, dataset: list[dict]) -> tuple[list[dict], dict]:
    rows = []
    for item in dataset:
        ans = assistant.ask(item["question"])
        context = "\n".join(h.chunk.text for h in ans.hits)
        hit_products = [h.chunk.product_id for h in ans.hits]
        rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "question": item["question"],
                "answer": ans.text,
                "sources": ans.sources,
                "correct": metrics.accuracy(ans.text, item),
                "refused": metrics.is_refusal(ans.text),
                "faithfulness": metrics.faithfulness(ans.text, context),
                "citations_valid": metrics.citations_valid(ans.text, len(ans.hits)),
                "retrieval_recall": metrics.retrieval_recall(
                    hit_products, item["expected_products"]
                ),
                "retrieval_ms": round(ans.retrieval_ms, 2),
                "ttft_ms": None
                if ans.generation.ttft_ms is None
                else round(ans.generation.ttft_ms, 1),
                "total_ms": round(ans.total_ms, 1),
            }
        )
    return rows, summarise(rows)


def summarise(rows: list[dict]) -> dict:
    def rate(rs, key):
        vals = [r[key] for r in rs if r[key] is not None]
        return round(mean(float(v) for v in vals), 3) if vals else None

    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    by_type = {}
    for t in sorted({r["type"] for r in rows}):
        rs = [r for r in rows if r["type"] == t]
        by_type[t] = {"n": len(rs), "accuracy": rate(rs, "correct")}
    totals = [r["total_ms"] for r in rows]
    ttfts = [r["ttft_ms"] for r in rows if r["ttft_ms"] is not None]
    return {
        "n": len(rows),
        "accuracy": rate(rows, "correct"),
        "answerable_accuracy": rate(answerable, "correct"),
        "refusal_accuracy": rate(unanswerable, "correct"),
        "false_refusal_rate": rate(answerable, "refused"),
        "faithfulness": rate(rows, "faithfulness"),
        "citation_validity": rate(rows, "citations_valid"),
        "retrieval_recall_at_k": rate(answerable, "retrieval_recall"),
        "latency_ms": {
            "total_p50": percentile(totals, 50),
            "total_p95": percentile(totals, 95),
            "ttft_p50": percentile(ttfts, 50),
            "ttft_p95": percentile(ttfts, 95),
        },
        "by_type": by_type,
    }


def run_metadata(config: dict, generator_name: str) -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "generator": generator_name,
        "git_commit": commit,
        "config": config,
        "machine": platform.platform(),
        "python": platform.python_version(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def write_run(out_dir: str | Path, rows: list[dict], summary: dict, meta: dict) -> Path:
    run_dir = Path(out_dir) / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (run_dir / "summary.json").write_text(
        json.dumps({**meta, "summary": summary}, indent=2, ensure_ascii=False)
    )
    return run_dir
