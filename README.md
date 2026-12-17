# SalesSLM

An offline assistant that answers salespeople's product questions with no internet connection.
It runs a small language model on the device (Gemma 4 E2B through the LiteRT-LM runtime) and
grounds every answer in the product catalogue with retrieval-augmented generation (RAG).

```
question ─▶ retrieve catalogue sections (BM25 / on-device embeddings / hybrid)
         ─▶ prompt: rules + few-shot examples + numbered excerpts
         ─▶ Gemma 4 E2B on LiteRT-LM (CPU / GPU / NPU)
         ─▶ short answer with [n] citations, or "I don't have that in the catalogue."
```

## Status

v0.1 is the Python core that will later sit behind the mobile app: catalogue ingestion,
retrieval, prompts, the LiteRT-LM model wrapper, and an evaluation harness. It ships with a
small **synthetic** catalogue (a fictional brand, Veritest) and a 34-question eval set.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,litert]"

# Baseline (no model needed): extractive answers from the retrieved lines
salesslm-ask --show-sources "What is the accuracy of the TG10?"
salesslm-eval

# Gemma 4 E2B on-device: put gemma-4-E2B-it.litertlm (from the Hugging Face repo
# litert-community/gemma-4-E2B-it-litert-lm, about 2.6 GB) in models/, then
salesslm-ask --config configs/gemma4_litert.toml
salesslm-eval --config configs/gemma4_litert.toml
```

Each eval run writes `runs/<timestamp>/results.jsonl` (every question, answer, sources,
scores and timings) and `summary.json` (metrics plus the config and git commit).

## Evaluation

| Metric | What it measures |
|---|---|
| accuracy | Answerable: every expected fact is in the answer. Unanswerable: the model refused. |
| false refusal rate | Answerable questions the model wrongly refused. |
| faithfulness | Share of numbers in the answer that appear in the retrieved excerpts (spec answers fail on invented numbers). |
| citation validity | Every `[n]` points at an excerpt that was actually given. |
| retrieval recall@k | Expected products present in the top-k excerpts. |
| latency | Time to first token and total time, p50 and p95. |

Baseline (extractive, BM25, k=4) on the sample set: accuracy 0.71, retrieval recall 1.0,
faithfulness 1.0. Its misses are paraphrases ("how much does it weigh" vs "Weight:",
"IP rating" vs "Ingress protection"), which is what the model and embeddings are for.

## Layout

```
src/salesslm/
  data/catalog.py        Markdown spec sheets -> section chunks
  retrieval/             BM25, dense (LiteRT EmbeddingEngine), hybrid (RRF)
  inference/prompting.py system prompt, few-shot turns, numbered excerpts
  inference/generators.py LiteRT-LM generator and the extractive baseline
  assistant.py           retrieve -> prompt -> generate
  eval/                  metrics and harness
configs/                 TOML run configs
prompts/                 system.txt, few_shot.txt
examples/catalog/        synthetic catalogue (fictional brand)
examples/eval/qa.jsonl   eval questions
tests/
```
