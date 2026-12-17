from pathlib import Path

import numpy as np

from salesslm.data.catalog import load_catalog, parse_front_matter, split_sections
from salesslm.retrieval.bm25 import tokenize
from salesslm.retrieval.retriever import Retriever

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "examples" / "catalog"


def test_front_matter_and_sections():
    meta, body = parse_front_matter(
        "---\nid: X1\nname: Acme X1\n---\n# T\nintro\n## Specs\n- a\n## Empty\n"
    )
    assert meta == {"id": "X1", "name": "Acme X1"}
    assert split_sections(body) == [("Specs", "- a")]


def test_catalog_chunks_carry_product_and_section():
    chunks = load_catalog(CATALOG)
    ids = {c.product_id for c in chunks}
    assert {"VT-UT40", "VT-TG10", "VT-PA64", "VT-P5", "VT-ECT20", "SERVICE"} <= ids
    spec = next(
        c for c in chunks if c.product_id == "VT-UT40" and c.section == "Key specifications"
    )
    assert spec.text.startswith("Veritest UT40 Ultrasonic Flaw Detector — Key specifications")


def test_tokenize_splits_model_numbers():
    assert {"vt-ut40", "vt", "ut40"} <= set(tokenize("VT-UT40"))


def test_bm25_finds_the_right_product():
    r = Retriever(load_catalog(CATALOG))
    assert r.search("TG10 accuracy", k=1)[0].chunk.product_id == "VT-TG10"
    assert r.search("LEMO connector", k=1)[0].chunk.product_id == "VT-P5"


def test_hybrid_mode_with_fake_embedder():
    chunks = load_catalog(CATALOG)
    vocab = sorted({t for c in chunks for t in tokenize(c.text)})
    index = {t: i for i, t in enumerate(vocab)}

    def embed(texts):
        m = np.zeros((len(texts), len(vocab)), dtype=np.float32)
        for row, t in enumerate(texts):
            for tok in tokenize(t):
                if tok in index:
                    m[row, index[tok]] += 1
        return m

    r = Retriever(chunks, embed=embed, mode="hybrid")
    assert r.search("PA64 weight", k=3)[0].chunk.product_id == "VT-PA64"
