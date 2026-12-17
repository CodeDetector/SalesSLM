# v1 plan (Dec 17 to Dec 23, 2026)

Goal: a working offline product-Q&A assistant with measured accuracy, faithfulness and
latency, explainable end to end.

| Day | Work | Status |
|---|---|---|
| Dec 17 | Python core: catalogue chunking, BM25, prompts, LiteRT-LM wrapper, eval harness, extractive baseline, tests | done |
| Dec 18 | Run the eval with Gemma 4 E2B on a laptop (CPU and GPU); record accuracy, faithfulness, TTFT | needs the model file |
| Dec 19 | Fix prompt failures from that run; add on-device embeddings (EmbeddingGemma via LiteRT EmbeddingEngine) and compare BM25 / dense / hybrid | |
| Dec 20-22 | Android shell (stretch): Kotlin + Jetpack Compose chat screen, LiteRT-LM Android API, catalogue chunks and index bundled as assets, same prompts | |
| Dec 23 | One-page design write-up: choices, trade-offs, numbers | |

## Design choices to explain

- **Section-level chunks** with the product name prepended: spec sheets are short and
  tabular, so a whole section keeps related facts together and model numbers stay searchable.
- **BM25 first, embeddings second**: model numbers and units are exact-match terms; embeddings
  fix paraphrases. Hybrid uses reciprocal rank fusion, so no score calibration is needed.
- **Brute-force vector search**: a catalogue is thousands of chunks, not millions, so a dot
  product over a normalised matrix beats an ANN index on a phone.
- **Refusal as a first-class answer**: "I don't have that in the catalogue" for prices,
  discounts and delivery dates, measured separately from accuracy.
- **Greedy decoding** (temperature 0) so eval runs are repeatable.
- **Faithfulness on numbers**: the costly hallucination in sales is a wrong spec or price.
- **Fresh conversation per question**: no context leaks between customers' questions, and the
  KV cache stays small on a phone.

## Open after v1

Fine-tuning (LoRA SFT) and the other sales tasks listed in AGENTS.md (lead qualification,
email drafting, call summaries, objection handling, CRM extraction).
