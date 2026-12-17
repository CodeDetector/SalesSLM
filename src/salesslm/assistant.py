"""The question-answering pipeline: retrieve catalogue excerpts, build the prompt, generate."""

from __future__ import annotations

import time
from dataclasses import dataclass

from .data.catalog import load_catalog
from .inference.generators import ExtractiveGenerator, Generation, Generator, LiteRTGenerator
from .inference.prompting import PromptTemplates, build_messages
from .retrieval.retriever import Hit, Retriever


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    retrieval_ms: float
    generation: Generation

    @property
    def total_ms(self) -> float:
        return self.retrieval_ms + self.generation.total_ms

    @property
    def sources(self) -> list[str]:
        return [h.chunk.title for h in self.hits]


class Assistant:
    def __init__(
        self, retriever: Retriever, generator: Generator, templates: PromptTemplates, top_k: int = 4
    ):
        self.retriever, self.generator, self.templates, self.top_k = (
            retriever,
            generator,
            templates,
            top_k,
        )

    def ask(self, question: str) -> Answer:
        start = time.perf_counter()
        hits = self.retriever.search(question, self.top_k)
        retrieval_ms = (time.perf_counter() - start) * 1000
        messages = build_messages(self.templates, question, hits)
        generation = self.generator.generate(messages, question, hits)
        return Answer(question, generation.text, hits, retrieval_ms, generation)

    @classmethod
    def from_config(cls, cfg: dict) -> Assistant:
        chunks = load_catalog(cfg["catalog"]["dir"])
        r_cfg = cfg.get("retrieval", {})
        embed = None
        emb_path = cfg.get("embedding", {}).get("model_path")
        if r_cfg.get("mode", "bm25") != "bm25":
            from .retrieval.dense import LiteRTEmbedder

            embed = LiteRTEmbedder(emb_path)
        retriever = Retriever(chunks, embed=embed, mode=r_cfg.get("mode", "bm25"))
        g_cfg = cfg.get("generator", {})
        if g_cfg.get("kind", "extractive") == "litert":
            generator = LiteRTGenerator(
                g_cfg["model_path"],
                backend=g_cfg.get("backend", "cpu"),
                max_output_tokens=g_cfg.get("max_output_tokens", 192),
                temperature=g_cfg.get("temperature", 0.0),
            )
        else:
            generator = ExtractiveGenerator()
        templates = PromptTemplates.load(cfg.get("prompts", {}).get("dir", "prompts"))
        return cls(retriever, generator, templates, top_k=r_cfg.get("top_k", 4))
