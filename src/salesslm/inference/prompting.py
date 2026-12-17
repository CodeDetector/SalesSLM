"""Prompt construction: a system prompt with rules, few-shot examples, and the retrieved
excerpts numbered so the model can cite them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..retrieval.retriever import Hit

REFUSAL = "I don't have that in the catalogue."


@dataclass
class PromptTemplates:
    system: str
    few_shot: list[tuple[str, str]]  # (user turn, model turn)

    @classmethod
    def load(cls, directory: str | Path) -> PromptTemplates:
        directory = Path(directory)
        system = (directory / "system.txt").read_text(encoding="utf-8").strip()
        few_shot = []
        shots_path = directory / "few_shot.txt"
        if shots_path.exists():
            for block in shots_path.read_text(encoding="utf-8").split("\n===\n"):
                user, _, answer = block.strip().rpartition("\nAnswer:")
                if user:
                    few_shot.append((user.strip(), answer.strip()))
        return cls(system=system, few_shot=few_shot)


def format_excerpts(hits: list[Hit]) -> str:
    lines = ["Catalogue excerpts:"]
    for i, hit in enumerate(hits, start=1):
        lines.append(f"[{i}] {hit.chunk.title}\n{hit.chunk.body}")
    return "\n".join(lines)


def build_user_turn(question: str, hits: list[Hit]) -> str:
    return f"{format_excerpts(hits)}\n\nQuestion: {question.strip()}"


def build_messages(templates: PromptTemplates, question: str, hits: list[Hit]) -> list[dict]:
    """Chat messages in the generic role/content shape. The few-shot examples are given as
    earlier turns, which small instruction-tuned models follow better than examples pasted
    inside the system prompt."""
    messages = [{"role": "system", "content": templates.system}]
    for user, answer in templates.few_shot:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": build_user_turn(question, hits)})
    return messages
