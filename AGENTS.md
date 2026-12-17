# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Copilot, Cursor, and similar) and human contributors working in this repository.

> **Status:** v0.1 holds the Python core for the first use case, offline Q&A over product docs (see `README.md` and `docs/PLAN.md`).
> Every item marked `TODO` is a placeholder. Replace it with the real decision once it is made, and keep this file current as the project grows.

---

## 1. What this project is

**SalesSLM** is a project to build a **Small Language Model (SLM) specialized for sales tasks**.
The aim is a compact, cheap-to-run model, fine-tuned on sales-domain data, that can handle common sales workflows with quality close to a large general-purpose LLM at much lower cost and latency.
It should also be able to run on-prem or on modest hardware.

### Target use cases (initial scope)

| Use case | Description |
|---|---|
| Lead qualification | Score and classify inbound leads (e.g. BANT/MEDDIC signals) from emails, forms, and notes. |
| Sales email drafting | Generate personalized outreach and follow-up emails. |
| Call / meeting summarization | Summarize transcripts into next steps, objections, and deal risks. |
| Objection handling | Suggest responses to common customer objections. |
| CRM data extraction | Pull structured fields (contacts, budget, timeline, stage) from unstructured text. |
| Q&A over product/pricing docs | Answer rep questions grounded in internal collateral (optionally with RAG). |

**v1 (decided Dec 17, 2026):** Q&A over product/pricing docs, offline and on-device, with RAG. Base model Gemma 4 E2B served by LiteRT-LM (INT4/mixed-precision `.litertlm`). The other use cases and fine-tuning are deferred.

### Non-goals

- Not a general-purpose chatbot.
- Not a replacement for the CRM itself. The model plugs into existing tools.
- `TODO:` Add other explicit non-goals.

---

## 2. High-level architecture

```
            ┌────────────────┐
 raw data → │ data pipeline  │ → cleaned / anonymized / formatted datasets
            └───────┬────────┘
                    ▼
            ┌────────────────┐
            │  fine-tuning   │ → base SLM + LoRA/QLoRA (or full FT) checkpoints
            └───────┬────────┘
                    ▼
            ┌────────────────┐
            │  evaluation    │ → task metrics, LLM-as-judge, regression suite
            └───────┬────────┘
                    ▼
            ┌────────────────┐
            │ serving / API  │ → inference server + integration endpoints
            └────────────────┘
```

`TODO:` Fill in these decisions:

- **Base model:** Gemma 4 E2B (`gemma-4-E2B-it.litertlm`, mixed 2/4/8-bit weights), chosen for v1. A fine-tuned model is a later step.
- **Fine-tuning approach:** LoRA / QLoRA / full fine-tune; SFT, then optionally DPO.
- **Frameworks:** e.g. PyTorch + Hugging Face `transformers` / `peft` / `trl`.
- **Serving:** on-device through LiteRT-LM (Python API for the laptop prototype, Android API for the app).
- **Experiment tracking:** e.g. Weights & Biases or MLflow.

---

## 3. Planned repository layout

This is the intended structure. Create directories as they are needed, and update this section when the layout changes.

```
SalesSLM/
├── AGENTS.md            # this file
├── README.md            # human-facing overview & quickstart
├── data/                # NOT committed: raw & processed datasets (gitignored)
├── models/              # NOT committed: .litertlm model files (gitignored)
├── docs/                # plan and design notes
├── examples/            # synthetic catalogue and eval set (fictional brand, no real data)
├── src/salesslm/
│   ├── data/            # ingestion, cleaning, PII scrubbing, formatting
│   ├── training/        # fine-tuning scripts & configs
│   ├── eval/            # evaluation harness, metrics, benchmark tasks
│   ├── inference/       # model loading, prompting, generation utilities
│   └── api/             # serving layer / integration endpoints
├── configs/             # TOML configs for data, retrieval, generation and eval runs
├── prompts/             # prompt templates per task
├── notebooks/           # exploration only; nothing production depends on these
├── scripts/             # CLI entry points (prepare_data, train, evaluate, serve)
└── tests/               # unit & integration tests
```

---

## 4. Development setup

`TODO:` Replace these placeholders once tooling is chosen.

```bash
# Environment (proposed: Python 3.11+)
python -m venv .venv && source .venv/bin/activate

# Common tasks
pip install -e ".[dev,litert]"
salesslm-ask  --config configs/default.toml "What is the accuracy of the TG10?"
salesslm-eval --config configs/default.toml          # extractive baseline, no model needed
salesslm-eval --config configs/gemma4_litert.toml    # Gemma 4 E2B on LiteRT-LM
# Planned: scripts for data prep, training (LoRA SFT) and serving

# Quality checks (proposed)
ruff check . && ruff format --check .
pytest
```

---

## 5. Rules for agents

### Do

- **Read this file first.** Then check `README.md` and any config referenced by the task.
- **Keep changes small and focused.** Make one logical change per commit, with a clear commit message.
- **Run lint and tests before committing** once they exist (see §4).
- **Put hyperparameters and paths in `configs/`**, not hard-coded in scripts.
- **Make runs reproducible:** set seeds and log the config, the data version, and the git commit for every training and eval run.
- **Add or update tests** when you change data processing, prompting, or eval logic.
- **Update this file** when you add a new top-level directory, command, or convention.

### Don't

- **Never commit data, model weights, or checkpoints.** Large artifacts go in external storage; reference them by path or URI only.
- **Never commit secrets** (API keys, HF tokens, CRM credentials). Use environment variables or a `.env` file, which is gitignored.
- **Never put real customer or prospect PII** in code, tests, prompts, fixtures, or notebooks. Use synthetic or anonymized examples.
- Don't add heavyweight dependencies without noting why in the PR description.
- Don't change evaluation datasets or metrics in the same change as a model or training change. Doing both at once makes results impossible to compare.

---

## 6. Data handling & privacy

Sales data often contains personal and commercially sensitive information, so:

- Run all ingested data through a **PII scrubbing/anonymization** step before it is used for training.
- Track **dataset provenance and licensing** for every source.
- Keep **held-out eval sets** strictly separate from training data, and never train on them.
- `TODO:` Document the actual data sources, their formats, and retention rules.

---

## 7. Evaluation

Every model candidate should be compared against a fixed baseline. Planned evaluation:

- **Task metrics:** classification F1 (lead qualification), field-level exact match/F1 (CRM extraction), ROUGE or similar plus human review (summaries/emails).
- **LLM-as-judge** scoring on generation tasks, using a fixed rubric.
- **Safety and tone checks:** no hallucinated pricing or commitments, professional tone, and no PII leakage.
- **Efficiency:** latency, tokens/sec, memory footprint, and cost per 1K requests.

`TODO:` Define the baseline model and the minimum bar for promoting a checkpoint.

---

## 8. Roadmap

- [ ] Finalize scope, base-model shortlist, and tech stack
- [ ] Scaffold repo (`pyproject.toml`, `src/`, `tests/`, lint/test CI)
- [ ] Data pipeline: ingestion, PII scrubbing, instruction formatting
- [ ] Baseline evaluation of off-the-shelf small models
- [ ] First SFT fine-tune (LoRA) on v1 tasks
- [ ] Evaluation harness + regression suite
- [ ] Inference server + example integration
- [ ] Optional: preference tuning (DPO), quantization, RAG over sales collateral

---

## 9. Getting help / open questions

Track decisions and open questions in GitHub Issues. When an agent is unsure about scope or a design choice, it should ask rather than guess, and note any assumption it made in the PR description.
