"""Command line entry points: ``salesslm-ask`` and ``salesslm-eval``."""

from __future__ import annotations

import argparse
import json
import sys

from .assistant import Assistant
from .config import load_config


def _assistant(args) -> tuple[Assistant, dict]:
    cfg = load_config(args.config)
    if getattr(args, "generator", None):
        cfg.setdefault("generator", {})["kind"] = args.generator
    if getattr(args, "model", None):
        cfg.setdefault("generator", {})["model_path"] = args.model
    return Assistant.from_config(cfg), cfg


def ask_main(argv=None):
    p = argparse.ArgumentParser(description="Ask the offline sales assistant a question.")
    p.add_argument("question", nargs="*", help="question; omit for an interactive prompt")
    p.add_argument("--config", default="configs/default.toml")
    p.add_argument("--generator", choices=["extractive", "litert"])
    p.add_argument("--model", help="path to a .litertlm model file")
    p.add_argument("--show-sources", action="store_true")
    args = p.parse_args(argv)
    assistant, _ = _assistant(args)

    def answer(q):
        a = assistant.ask(q)
        print(a.text)
        if args.show_sources:
            for i, s in enumerate(a.sources, 1):
                print(f"  [{i}] {s}")
        ttft = f", first token {a.generation.ttft_ms:.0f} ms" if a.generation.ttft_ms else ""
        print(f"  ({a.total_ms:.0f} ms total{ttft})", file=sys.stderr)

    if args.question:
        answer(" ".join(args.question))
        return
    while True:
        try:
            q = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q:
            answer(q)


def eval_main(argv=None):
    from .eval.harness import evaluate, load_dataset, run_metadata, write_run

    p = argparse.ArgumentParser(description="Run the SalesSLM eval set.")
    p.add_argument("--config", default="configs/default.toml")
    p.add_argument("--generator", choices=["extractive", "litert"])
    p.add_argument("--model", help="path to a .litertlm model file")
    p.add_argument("--no-write", action="store_true", help="print the summary only")
    args = p.parse_args(argv)
    assistant, cfg = _assistant(args)
    rows, summary = evaluate(assistant, load_dataset(cfg["eval"]["dataset"]))
    print(json.dumps(summary, indent=2))
    if not args.no_write:
        run_dir = write_run(
            cfg["eval"].get("out_dir", "runs"),
            rows,
            summary,
            run_metadata(cfg, assistant.generator.name),
        )
        print(f"wrote {run_dir}", file=sys.stderr)
