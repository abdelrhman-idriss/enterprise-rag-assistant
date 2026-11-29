#!/usr/bin/env python3
"""
Local RAG over ./docs/**/*.md with Ollama, tuned for a 4-core, CPU-only PC.

    pip install requests numpy
    python rag.py

Commands at the prompt:  /debug (show scores + timings)   /reindex   /quit

What makes it fast:
  - embeddings cached on disk per file; only new/changed files are re-embedded
  - vectors pre-normalized -> search is one matrix-vector product
  - small, capped context (CONTEXT_WORD_BUDGET) -> short prompt eval on CPU
  - irrelevant questions answered "I don't know" without calling the LLM
  - both models preloaded at startup with the exact options used later
    (different options would force Ollama to reload the model)

What makes it accurate:
  - nomic-embed-text task prefixes (search_document: / search_query:)
  - heading-aware chunks: every chunk carries "file > H1 > H2" so it keeps its meaning
  - hybrid search: vectors + BM25 keywords, merged with reciprocal rank fusion
  - thinking disabled so the answer isn't cut off by num_predict
"""
import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import requests

# ------------------------------------------------------------------ config
OLLAMA = "http://127.0.0.1:11434"  # not "localhost": on Windows that costs ~2 s per new connection
EMBED_MODEL = "nomic-embed-text:latest"
CHAT_MODEL = "qwen3:4b-instruct"  # follows "context only" rules better & ~2x faster than the uncensored finetune
# CHAT_MODEL = "hf.co/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive:Q4_K_M"
DOCS_DIR = Path("docs")
CACHE_DIR = Path(".rag_cache")

NUM_THREAD = 4             # physical CPU cores
CHUNK_MAX_WORDS = 180      # smaller chunks = more precise retrieval
TOP_K = 4                  # max chunks sent to the LLM
CONTEXT_WORD_BUDGET = 550  # cap on context size: the biggest speed knob on CPU
CANDIDATES = 20            # results taken from each retriever before fusion
MIN_SIM = 0.50             # best cosine below this -> "I don't know" (tune with /debug)
REL_GAP = 0.10             # drop chunks scoring this far below the best one (unless keyword hit)
NUM_CTX = 2048             # system prompt + ~550 words of context + answer fit easily
NUM_PREDICT = 200
EMBED_BATCH = 32

DOC_PREFIX = "search_document: "   # nomic-embed-text was trained with these
QUERY_PREFIX = "search_query: "
INDEX_VERSION = 1                  # bump to force a full re-index after code changes

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages. "
    "Be brief and direct: 1-3 sentences. "
    "If the passages do not contain the answer, reply exactly: I don't know."
)
CHAT_OPTIONS = {
    "temperature": 0,
    "num_ctx": NUM_CTX,
    "num_predict": NUM_PREDICT,
    "num_thread": NUM_THREAD,
}
EMBED_OPTIONS = {"num_thread": NUM_THREAD}

session = requests.Session()  # reuses the HTTP connection to Ollama


# ---------------------------------------------------------------- chunking
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


def chunk_label(c):
    return f"{c['file']} > {c['section']}" if c["section"] else c["file"]


def doc_text(c):
    return f"{chunk_label(c)}\n{c['text']}"


def _split_long(block):
    """Split a block longer than CHUNK_MAX_WORDS on line boundaries (or words)."""
    pieces, cur, n = [], [], 0
    for line in block.splitlines():
        words = line.split()
        while len(words) > CHUNK_MAX_WORDS:  # one enormous line
            if cur:
                pieces.append("\n".join(cur))
                cur, n = [], 0
            pieces.append(" ".join(words[:CHUNK_MAX_WORDS]))
            words = words[CHUNK_MAX_WORDS:]
            line = " ".join(words)
        if cur and n + len(words) > CHUNK_MAX_WORDS:
            pieces.append("\n".join(cur))
            cur, n = [], 0
        cur.append(line)
        n += len(words)
    if cur:
        pieces.append("\n".join(cur))
    return [p for p in pieces if p.strip()]


def chunk_markdown(path):
    """Paragraphs grouped under their heading path, merged up to CHUNK_MAX_WORDS.
    Code fences are kept intact (blank lines inside them don't split)."""
    rel = path.relative_to(DOCS_DIR).as_posix()
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    stack, blocks, buf, in_code = [], [], [], False

    def flush():
        text = "\n".join(buf).strip()
        buf.clear()
        if text:
            blocks.append((" > ".join(t for _, t in stack), text))

    for line in lines:
        if FENCE_RE.match(line):
            in_code = not in_code
        elif not in_code:
            m = HEADING_RE.match(line)
            if m:
                flush()
                level = len(m.group(1))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, m.group(2)))
                continue
            if not line.strip():
                flush()
                continue
        buf.append(line)
    flush()

    chunks, cur, cur_sec, n = [], [], None, 0
    for section, block in blocks:
        for piece in _split_long(block):
            w = len(piece.split())
            if cur and (section != cur_sec or n + w > CHUNK_MAX_WORDS):
                chunks.append({"file": rel, "section": cur_sec, "text": "\n\n".join(cur)})
                cur, n = [], 0
            cur.append(piece)
            cur_sec = section
            n += w
    if cur:
        chunks.append({"file": rel, "section": cur_sec, "text": "\n\n".join(cur)})
    return chunks


# --------------------------------------------------------------- embedding
def embed(texts):
    out = []
    for i in range(0, len(texts), EMBED_BATCH):
        r = session.post(f"{OLLAMA}/api/embed", json={
            "model": EMBED_MODEL,
            "input": texts[i:i + EMBED_BATCH],
            "keep_alive": -1,
            "options": EMBED_OPTIONS,
        }, timeout=600)
        r.raise_for_status()
        out.extend(r.json()["embeddings"])
    v = np.asarray(out, dtype=np.float32)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return v


# -------------------------------------------------------------------- BM25
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
STOPWORDS = set(
    "a an the and or but of to in on for with as at by from is are was were be been "
    "it its this that these those what which who whom how why when where do does did "
    "can could should would will i you he she they we me my your our their there here "
    "about into than then so if not no yes".split()
)


def tokenize(text):
    """Lowercased words minus stopwords; ALL-CAPS acronyms (IT, HR, US) are always kept."""
    out = []
    for t in TOKEN_RE.findall(text):
        low = t.lower()
        if low not in STOPWORDS or (len(t) > 1 and t.isupper()):
            out.append(low)
    return out


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        toks = [tokenize(d) for d in docs]
        self.n = len(docs)
        dl = np.array([len(t) for t in toks], dtype=np.float32)
        avgdl = max(float(dl.mean()) if self.n else 1.0, 1.0)
        self.k1 = k1
        self.norm = k1 * (1 - b + b * dl / avgdl)
        postings = defaultdict(lambda: ([], []))
        for i, t in enumerate(toks):
            for term, tf in Counter(t).items():
                postings[term][0].append(i)
                postings[term][1].append(tf)
        self.index = {}
        for term, (ids, tfs) in postings.items():
            idf = math.log(1 + (self.n - len(ids) + 0.5) / (len(ids) + 0.5))
            self.index[term] = (np.array(ids), np.array(tfs, dtype=np.float32), idf)

    def scores(self, query):
        s = np.zeros(self.n, dtype=np.float32)
        for term in set(tokenize(query)):
            hit = self.index.get(term)
            if hit:
                ids, tf, idf = hit
                s[ids] += idf * tf * (self.k1 + 1) / (tf + self.norm[ids])
        return s


# ------------------------------------------------------------------- index
def _file_key(path):
    h = hashlib.sha1(f"{INDEX_VERSION}|{EMBED_MODEL}|{CHUNK_MAX_WORDS}|{path.as_posix()}|".encode())
    h.update(path.read_bytes())
    return h.hexdigest()


def load_index(force=False):
    meta_path, vec_path = CACHE_DIR / "chunks.json", CACHE_DIR / "vectors.npz"
    old_meta, old_vecs = {}, {}
    if not force and meta_path.exists() and vec_path.exists():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            with np.load(vec_path) as z:
                old_vecs = {k: z[k] for k in z.files}
        except Exception:
            old_meta, old_vecs = {}, {}

    meta, vecs, embedded = {}, {}, 0
    for path in sorted(DOCS_DIR.rglob("*.md")):
        key = _file_key(path)
        if key in old_meta and key in old_vecs:
            meta[key], vecs[key] = old_meta[key], old_vecs[key]
            continue
        chunks = chunk_markdown(path)
        if not chunks:
            continue
        print(f"  embedding {path.as_posix()} ({len(chunks)} chunks)")
        vecs[key] = embed([DOC_PREFIX + doc_text(c) for c in chunks])
        meta[key] = chunks
        embedded += len(chunks)

    if embedded or meta.keys() != old_meta.keys():
        CACHE_DIR.mkdir(exist_ok=True)
        tmp = CACHE_DIR / "vectors.tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **vecs)
        os.replace(tmp, vec_path)
        tmp = CACHE_DIR / "chunks.tmp"
        tmp.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp, meta_path)

    chunks = [c for k in meta for c in meta[k]]
    vectors = np.vstack([vecs[k] for k in meta]) if meta else np.zeros((0, 1), np.float32)
    return chunks, vectors


class Retriever:
    def __init__(self, chunks, vectors):
        self.chunks, self.vectors = chunks, vectors
        self.bm25 = BM25([doc_text(c) for c in chunks])

    def search(self, question):
        q = embed([QUERY_PREFIX + question])[0]
        cos = self.vectors @ q
        kw = self.bm25.scores(question)
        fused = defaultdict(float)  # reciprocal rank fusion
        for rank, i in enumerate(np.argsort(-cos)[:CANDIDATES]):
            fused[int(i)] += 1.0 / (60 + rank)
        for rank, i in enumerate(np.argsort(-kw)[:CANDIDATES]):
            if kw[i] <= 0:
                break
            fused[int(i)] += 1.0 / (60 + rank)
        order = sorted(fused, key=fused.get, reverse=True)
        return order, cos, kw

    def select(self, order, cos, kw):
        """Pick up to TOP_K chunks within the word budget; [] means nothing relevant."""
        best = float(cos.max())
        if best < MIN_SIM:
            return []
        floor = max(MIN_SIM, best - REL_GAP)
        strong_kw = 0.5 * float(kw.max())
        picked, words = [], 0
        for i in order:
            if len(picked) == TOP_K:
                break
            if cos[i] < floor and not (strong_kw > 0 and kw[i] >= strong_kw):
                continue  # padding with weak chunks hurts both speed and accuracy
            w = len(self.chunks[i]["text"].split())
            if picked and words + w > CONTEXT_WORD_BUDGET:
                continue
            picked.append(i)
            words += w
        return picked


# --------------------------------------------------------------------- LLM
class ThinkFilter:
    """Hides <think>...</think> in case the model still reasons inline."""

    def __init__(self):
        self.buf, self.inside = "", False

    def feed(self, text):
        self.buf += text
        out = []
        while True:
            tag = "</think>" if self.inside else "<think>"
            idx = self.buf.find(tag)
            if idx == -1:
                safe = max(len(self.buf) - (len(tag) - 1), 0)  # keep a possible partial tag
                if not self.inside:
                    out.append(self.buf[:safe])
                self.buf = self.buf[safe:]
                return "".join(out)
            if not self.inside:
                out.append(self.buf[:idx])
            self.buf = self.buf[idx + len(tag):]
            self.inside = not self.inside

    def flush(self):
        rest = "" if self.inside else self.buf
        self.buf = ""
        return rest


def ask_llm(context, question):
    payload = {
        "model": CHAT_MODEL,
        "stream": True,
        "keep_alive": -1,
        "think": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        "options": CHAT_OPTIONS,
    }
    r = session.post(f"{OLLAMA}/api/chat", json=payload, stream=True, timeout=600)
    if r.status_code == 400 and "think" in r.text:  # model has no thinking switch
        payload.pop("think")
        r = session.post(f"{OLLAMA}/api/chat", json=payload, stream=True, timeout=600)
    r.raise_for_status()

    filt, answer, stats = ThinkFilter(), [], {}
    with r:
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line)
            if "error" in msg:
                raise RuntimeError(msg["error"])
            text = filt.feed(msg.get("message", {}).get("content", ""))
            if not answer:
                text = text.lstrip()
            if text:
                answer.append(text)
                print(text, end="", flush=True)
            if msg.get("done"):
                stats = msg  # no break: reading to the end keeps the connection reusable
    tail = filt.flush()
    if not answer:
        tail = tail.lstrip()
    answer.append(tail)
    print(tail, flush=True)
    return "".join(answer).strip(), stats


def warm_up_chat_model():
    """Load the chat model in the background, with the same options used later."""
    try:
        requests.post(f"{OLLAMA}/api/chat", json={
            "model": CHAT_MODEL, "messages": [], "keep_alive": -1, "options": CHAT_OPTIONS,
        }, timeout=600)
    except requests.RequestException:
        pass


# -------------------------------------------------------------------- main
def main():
    try:
        tags = session.get(f"{OLLAMA}/api/tags", timeout=5).json()
    except requests.RequestException:
        raise SystemExit(f"Can't reach Ollama at {OLLAMA}. Start it with: ollama serve") from None
    installed = {m["name"] for m in tags.get("models", [])}
    for m in (EMBED_MODEL, CHAT_MODEL):
        if m not in installed:
            print(f"warning: {m} is not installed. Run: ollama pull {m}")
    if not DOCS_DIR.is_dir():
        raise SystemExit(f"Folder not found: {DOCS_DIR.resolve()}")

    threading.Thread(target=warm_up_chat_model, daemon=True).start()

    def build(force=False):
        t = time.perf_counter()
        chunks, vectors = load_index(force)
        if not chunks:
            raise SystemExit(f"No markdown content found in {DOCS_DIR}/")
        files = len({c["file"] for c in chunks})
        print(f"Indexed {len(chunks)} chunks from {files} files in {time.perf_counter() - t:.1f}s\n")
        return chunks, Retriever(chunks, vectors)

    chunks, retriever = build()
    debug = False

    while True:
        try:
            question = input("Ask: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question in ("/quit", "/exit"):
            break
        if question == "/debug":
            debug = not debug
            print(f"debug {'on' if debug else 'off'}\n")
            continue
        if question == "/reindex":
            chunks, retriever = build(force=True)
            continue

        t0 = time.perf_counter()
        try:
            order, cos, kw = retriever.search(question)
        except requests.RequestException as e:
            print(f"[embedding error] {e}\n")
            continue
        picked = retriever.select(order, cos, kw)
        t_retrieve = time.perf_counter() - t0

        if debug:
            print(f"  best cosine {cos.max():.3f} (MIN_SIM {MIN_SIM})")
            for i in order[:8]:
                mark = "*" if i in picked else " "
                print(f"  {mark} cos={cos[i]:.3f} bm25={kw[i]:5.2f}  {chunk_label(chunks[i])}")

        if not picked:
            print("\nAnswer: I don't know.\n")
            continue

        context = "\n\n".join(
            f"[{n}] {chunk_label(chunks[i])}\n{chunks[i]['text']}" for n, i in enumerate(picked, 1)
        )
        print("\nAnswer: ", end="", flush=True)
        try:
            answer, stats = ask_llm(context, question)
        except (requests.RequestException, RuntimeError) as e:
            print(f"\n[LLM error] {e}\n")
            continue

        if not answer.lower().startswith("i don't know"):
            print("Sources: " + "; ".join(dict.fromkeys(chunk_label(chunks[i]) for i in picked)))
        if debug and stats:
            print(
                f"  retrieval {t_retrieve * 1000:.0f} ms | "
                f"prompt {stats.get('prompt_eval_count', 0)} tok in {stats.get('prompt_eval_duration', 0) / 1e9:.1f}s | "
                f"answer {stats.get('eval_count', 0)} tok in {stats.get('eval_duration', 0) / 1e9:.1f}s"
            )
        print()


if __name__ == "__main__":
    main()
