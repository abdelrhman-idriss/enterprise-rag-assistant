"""Unit tests for the parts of rag.py that don't need a running Ollama server."""
import numpy as np
import pytest

import rag


# ---------------------------------------------------------------- chunking
@pytest.fixture
def docs_dir(tmp_path, monkeypatch):
    d = tmp_path / "docs"
    d.mkdir()
    monkeypatch.setattr(rag, "DOCS_DIR", d)
    return d


def test_chunks_carry_heading_path(docs_dir):
    f = docs_dir / "guide.md"
    f.write_text("# Guide\n\n## Setup\nInstall it.\n\n## Usage\nRun it.\n", encoding="utf-8")
    chunks = rag.chunk_markdown(f)
    assert [c["section"] for c in chunks] == ["Guide > Setup", "Guide > Usage"]
    assert all(c["file"] == "guide.md" for c in chunks)
    assert rag.chunk_label(chunks[0]) == "guide.md > Guide > Setup"


def test_heading_stack_pops_to_parent_level(docs_dir):
    f = docs_dir / "a.md"
    f.write_text("# A\n## B\n### C\ntext c\n## D\ntext d\n", encoding="utf-8")
    sections = [c["section"] for c in rag.chunk_markdown(f)]
    assert sections == ["A > B > C", "A > D"]


def test_code_fence_is_not_split_and_hashes_inside_are_not_headings(docs_dir):
    f = docs_dir / "code.md"
    f.write_text("# Code\n```\n# not a heading\n\nstill code\n```\n", encoding="utf-8")
    chunks = rag.chunk_markdown(f)
    assert len(chunks) == 1
    assert "# not a heading" in chunks[0]["text"]
    assert "still code" in chunks[0]["text"]


def test_split_long_respects_word_limit(monkeypatch):
    monkeypatch.setattr(rag, "CHUNK_MAX_WORDS", 10)
    block = " ".join(f"w{i}" for i in range(35))
    pieces = rag._split_long(block)
    assert all(len(p.split()) <= 10 for p in pieces)
    assert " ".join(pieces).split() == block.split()


# -------------------------------------------------------------------- BM25
def test_tokenize_drops_stopwords_but_keeps_acronyms():
    assert rag.tokenize("Who is the IT contact?") == ["it", "contact"]


def test_bm25_ranks_matching_doc_first():
    docs = ["expense receipts approvals", "safety exits hazards", "screen lock passwords"]
    scores = rag.BM25(docs).scores("how do I submit receipts")
    assert int(np.argmax(scores)) == 0
    assert scores[1] == 0 and scores[2] == 0


# ------------------------------------------------------------- think filter
def test_think_filter_hides_reasoning_across_stream_chunks():
    f = rag.ThinkFilter()
    out = "".join(f.feed(p) for p in ["Hel", "lo <thi", "nk>secret</th", "ink> world"])
    out += f.flush()
    assert out == "Hello  world"


# ---------------------------------------------------------------- selection
def _retriever(texts):
    chunks = [{"file": "f.md", "section": f"S{i}", "text": t} for i, t in enumerate(texts)]
    return rag.Retriever(chunks, np.zeros((len(chunks), 4), np.float32))


def test_select_returns_nothing_below_min_sim():
    r = _retriever(["a", "b"])
    cos = np.array([rag.MIN_SIM - 0.01, 0.1], np.float32)
    assert r.select([0, 1], cos, np.zeros(2, np.float32)) == []


def test_select_drops_chunks_far_below_best_unless_keyword_hit():
    r = _retriever(["a", "b", "c"])
    cos = np.array([0.80, 0.75, 0.55], np.float32)
    assert r.select([0, 1, 2], cos, np.zeros(3, np.float32)) == [0, 1]
    kw = np.array([0.0, 0.0, 5.0], np.float32)  # strong keyword match rescues chunk 2
    assert r.select([0, 1, 2], cos, kw) == [0, 1, 2]


def test_select_respects_top_k_and_word_budget(monkeypatch):
    monkeypatch.setattr(rag, "TOP_K", 2)
    r = _retriever(["x"] * 5)
    cos = np.full(5, 0.9, np.float32)
    assert len(r.select(list(range(5)), cos, np.zeros(5, np.float32))) == 2

    monkeypatch.setattr(rag, "TOP_K", 10)
    monkeypatch.setattr(rag, "CONTEXT_WORD_BUDGET", 5)
    r = _retriever(["one two three", "four five six", "seven"])
    picked = r.select([0, 1, 2], np.full(3, 0.9, np.float32), np.zeros(3, np.float32))
    assert picked == [0, 2]
