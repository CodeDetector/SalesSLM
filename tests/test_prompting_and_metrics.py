from pathlib import Path

from salesslm.data.catalog import Chunk
from salesslm.eval import metrics
from salesslm.inference.prompting import REFUSAL, PromptTemplates, build_messages
from salesslm.retrieval.retriever import Hit

ROOT = Path(__file__).resolve().parents[1]


def _hit(body="- Weight: 1.3 kg"):
    return Hit(Chunk("X#0", "X", "Acme X", "Specs", body), 1.0)


def test_templates_load_with_few_shot_pairs():
    t = PromptTemplates.load(ROOT / "prompts")
    assert REFUSAL in t.system
    assert len(t.few_shot) == 2
    assert t.few_shot[1][1] == REFUSAL


def test_messages_number_the_excerpts():
    t = PromptTemplates.load(ROOT / "prompts")
    msgs = build_messages(t, "How heavy?", [_hit(), _hit("- IP66")])
    assert msgs[0]["role"] == "system"
    assert msgs[-1]["role"] == "user"
    assert "[1] Acme X — Specs" in msgs[-1]["content"]
    assert "[2] Acme X — Specs" in msgs[-1]["content"]
    assert msgs[-1]["content"].endswith("Question: How heavy?")


def test_accuracy_rules():
    item = {"answerable": True, "must_include": [["1.3 kg"]]}
    assert metrics.accuracy("It weighs 1.3 kg [1].", item)
    assert not metrics.accuracy("It weighs 1.5 kg [1].", item)
    assert not metrics.accuracy(REFUSAL, item)
    assert metrics.accuracy(REFUSAL, {"answerable": False, "must_include": []})


def test_faithfulness_counts_ungrounded_numbers():
    ctx = "Weight: 1.3 kg. Battery: 10 hours."
    assert metrics.faithfulness("1.3 kg and 10 hours [1]", ctx) == 1.0
    assert metrics.faithfulness("1.3 kg and 12 hours [1]", ctx) == 0.5
    assert metrics.faithfulness("It is light.", ctx) is None


def test_citations_must_point_at_real_excerpts():
    assert metrics.citations_valid("a [1] b [2]", 2)
    assert not metrics.citations_valid("a [3]", 2)
