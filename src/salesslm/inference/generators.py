"""Answer generators.

- ``LiteRTGenerator`` runs Gemma 4 E2B (or any .litertlm model) on-device through LiteRT-LM.
- ``ExtractiveGenerator`` is a no-model baseline: it returns the catalogue lines that best
  overlap the question. It gives the eval harness a fixed baseline to beat and lets tests
  run without a 2.5 GB model file.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

from ..retrieval.bm25 import tokenize
from ..retrieval.retriever import Hit
from .prompting import REFUSAL


@dataclass
class Generation:
    text: str
    ttft_ms: float | None = None  # time to first token
    total_ms: float = 0.0
    meta: dict = field(default_factory=dict)


class Generator(Protocol):
    name: str

    def generate(self, messages: list[dict], question: str, hits: list[Hit]) -> Generation: ...


class ExtractiveGenerator:
    name = "extractive-baseline"

    def __init__(self, min_overlap: float = 0.34, max_lines: int = 2):
        self.min_overlap, self.max_lines = min_overlap, max_lines

    def generate(self, messages, question, hits):
        start = time.perf_counter()
        q_terms = set(tokenize(question))
        candidates = []
        for rank, hit in enumerate(hits, start=1):
            context_terms = set(tokenize(hit.chunk.title))
            for line in hit.chunk.body.splitlines():
                line = line.strip().lstrip("-").strip()
                if not line:
                    continue
                terms = set(tokenize(line)) | context_terms
                overlap = len(q_terms & terms) / max(len(q_terms), 1)
                candidates.append((overlap, -rank, line, rank))
        candidates.sort(reverse=True)
        picked = [c for c in candidates[: self.max_lines] if c[0] >= self.min_overlap]
        if not picked:
            text = REFUSAL
        else:
            text = " ".join(f"{line} [{rank}]" for _, _, line, rank in picked)
        ms = (time.perf_counter() - start) * 1000
        return Generation(text=text, ttft_ms=ms, total_ms=ms)


class LiteRTGenerator:
    """Gemma 4 E2B through LiteRT-LM. One engine is loaded once; each question gets a fresh
    conversation so answers do not leak context from earlier questions."""

    name = "litert-lm"

    def __init__(
        self,
        model_path: str,
        backend: str = "cpu",
        max_output_tokens: int = 192,
        temperature: float = 0.0,
        cache_dir: str | None = None,
    ):
        import litert_lm

        litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
        self._lm = litert_lm
        backends = {
            "cpu": litert_lm.Backend.CPU,
            "gpu": litert_lm.Backend.GPU,
            "npu": litert_lm.Backend.NPU,
        }
        self.engine = litert_lm.Engine(model_path, backend=backends[backend](), cache_dir=cache_dir)
        self.max_output_tokens = max_output_tokens
        # temperature 0 = greedy, so eval runs are repeatable
        self.sampler = litert_lm.SamplerConfig(top_k=1, temperature=temperature, seed=0)
        self.name = f"litert-lm:{model_path.rsplit('/', 1)[-1]}:{backend}"

    def generate(self, messages, question, hits):
        system = messages[0]["content"]
        history = [
            self._lm.Message.user(m["content"])
            if m["role"] == "user"
            else self._lm.Message.model(m["content"])
            for m in messages[1:-1]
        ]
        start = time.perf_counter()
        ttft = None
        parts: list[str] = []
        with self.engine.create_conversation(
            messages=history,
            system_message=system,
            sampler_config=self.sampler,
            max_output_tokens=self.max_output_tokens,
        ) as conversation:
            for chunk in conversation.send_message_async(messages[-1]["content"]):
                for item in chunk.get("content", []):
                    if item.get("type") == "text" and item.get("text"):
                        if ttft is None:
                            ttft = (time.perf_counter() - start) * 1000
                        parts.append(item["text"])
        total = (time.perf_counter() - start) * 1000
        return Generation(text="".join(parts).strip(), ttft_ms=ttft, total_ms=total)

    def close(self):
        self.engine.close()
