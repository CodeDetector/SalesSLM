import sys
import types
from pathlib import Path

from salesslm.assistant import Assistant
from salesslm.config import load_config
from salesslm.eval.harness import evaluate, load_dataset

ROOT = Path(__file__).resolve().parents[1]


def _cfg(**generator):
    cfg = load_config(ROOT / "configs" / "default.toml")
    cfg["catalog"]["dir"] = str(ROOT / "examples" / "catalog")
    cfg["prompts"]["dir"] = str(ROOT / "prompts")
    cfg["generator"].update(generator)
    return cfg


def test_baseline_answers_and_refuses():
    a = Assistant.from_config(_cfg(kind="extractive"))
    assert "0.03 mm" in a.ask("What is the accuracy of the TG10?").text
    assert a.ask("Does the UT40 support Bluetooth?").text == "I don't have that in the catalogue."


def test_eval_harness_runs_end_to_end():
    a = Assistant.from_config(_cfg(kind="extractive"))
    data = load_dataset(ROOT / "examples" / "eval" / "qa.jsonl")
    rows, summary = evaluate(a, data)
    assert summary["n"] == len(data) == len(rows)
    assert summary["retrieval_recall_at_k"] == 1.0
    assert 0 <= summary["accuracy"] <= 1


def test_litert_generator_wiring(monkeypatch):
    """Exercise LiteRTGenerator against a fake litert_lm module, so the call shapes are
    tested without the 2.5 GB model."""
    seen = {}

    class Conv:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def send_message_async(self, text):
            seen["user"] = text
            yield {"content": [{"type": "text", "text": "It weighs 1.3 kg "}]}
            yield {"content": [{"type": "text", "text": "[1]."}]}

    class Engine:
        def __init__(self, path, backend=None, cache_dir=None):
            seen["path"], seen["backend"] = path, backend

        def create_conversation(self, **kw):
            seen.update(kw)
            return Conv()

        def close(self):
            pass

    fake = types.SimpleNamespace(
        Engine=Engine,
        Backend=types.SimpleNamespace(CPU=lambda: "cpu", GPU=lambda: "gpu", NPU=lambda: "npu"),
        SamplerConfig=lambda **kw: kw,
        Message=types.SimpleNamespace(user=lambda c: ("user", c), model=lambda c: ("model", c)),
        LogSeverity=types.SimpleNamespace(ERROR=3),
        set_min_log_severity=lambda level: None,
    )
    monkeypatch.setitem(sys.modules, "litert_lm", fake)
    a = Assistant.from_config(_cfg(kind="litert", model_path="m.litertlm", backend="gpu"))
    ans = a.ask("How much does the UT40 weigh?")
    assert ans.text == "It weighs 1.3 kg [1]."
    assert seen["backend"] == "gpu"
    assert "Rules:" in seen["system_message"]
    assert seen["messages"][0][0] == "user" and seen["messages"][1][0] == "model"
    assert seen["user"].endswith("Question: How much does the UT40 weigh?")
    assert ans.generation.ttft_ms is not None
