"""BM25 over all of Wikipedia: one memory-mapped index segment per shard.

BM25Index keeps a Python dict of terms and builds its postings from Python
lists, which does not fit in memory for ~10 million paragraphs. This index
gives the same scores and rankings (char_bigrams terms, Lucene BM25) with:

* terms as integers: a bigram is (code point 1) << 21 | (code point 2); a
  one-character run is (code point) << 21 | 0x1FFFFF (not a code point),
  so terms and integers correspond one to one, and a whole batch of
  paragraphs is turned into terms with numpy;
* one segment per shard on disk (sorted term codes, CSR postings, document
  lengths) read through memory maps, so a query only touches the postings
  of its own terms;
* corpus-wide statistics (number of documents, mean length, document
  frequency of every term, summed over the segments), so the scores equal
  those of one index over everything;
* the paragraphs themselves in an Arrow file per segment, read by row.

Documents are numbered across the segments in order; equal scores go to
the lower number, as in BM25Index.search.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

from webbot.data.jawiki import Paragraph

from .bm25 import normalize
from .paragraphs import index_text

SHIFT = 21
SINGLE = (1 << SHIFT) - 1  # second half of a one-character term: not a code point
_SPACE_CODES = np.array([c for c in range(0x110000) if chr(c).isspace()], dtype=np.int64)


def term_codes(texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """(codes, text index of each code) for the char_bigrams terms of texts,
    in order. The normalized texts are joined by spaces, so no term spans
    two texts."""
    norms = [normalize(t) for t in texts]
    joined = " " + " ".join(norms) + " "
    cps = np.frombuffer(joined.encode("utf-32-le"), dtype=np.uint32).astype(np.int64)
    space = np.isin(cps, _SPACE_CODES)
    lengths = np.array([len(n) for n in norms], dtype=np.int64)
    starts = 1 + np.concatenate([[0], np.cumsum(lengths + 1)[:-1]]).astype(np.int64)
    doc = np.searchsorted(starts, np.arange(len(cps)), side="right") - 1
    bigram = ~space[:-1] & ~space[1:]  # positions i where cps[i], cps[i + 1] form a term
    single = ~space[1:-1] & space[:-2] & space[2:]  # a non-space between spaces (at i + 1)
    codes = np.concatenate([(cps[:-1][bigram] << SHIFT) | cps[1:][bigram],
                            (cps[1:-1][single] << SHIFT) | SINGLE])
    docs = np.concatenate([doc[:-1][bigram], doc[1:-1][single]])
    pos = np.concatenate([np.flatnonzero(bigram), np.flatnonzero(single) + 1])
    order = np.argsort(pos, kind="stable")
    return codes[order], docs[order]


def query_codes(query: str) -> list[int]:
    """The query's distinct term codes, in order."""
    codes, _ = term_codes([query])
    return list(dict.fromkeys(codes.tolist()))


class _Segment:
    def __init__(self, directory: Path):
        load = lambda name: np.load(directory / f"{name}.npy", mmap_mode="r")  # noqa: E731
        self.codes, self.offsets = load("codes"), load("offsets")
        self.doc_ids, self.tfs, self.doc_len = load("doc_ids"), load("tfs"), load("doc_len")
        self.paragraphs = ipc.open_file(pa.memory_map(str(directory / "paragraphs.arrow"))).read_all()

    def postings(self, code: int) -> tuple[np.ndarray, np.ndarray]:
        i = int(np.searchsorted(self.codes, code))
        if i == len(self.codes) or self.codes[i] != code:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        lo, hi = int(self.offsets[i]), int(self.offsets[i + 1])
        return np.asarray(self.doc_ids[lo:hi]), np.asarray(self.tfs[lo:hi])


def build_segment(paragraphs: Iterable[Paragraph], directory: str | Path, batch: int = 20000) -> int:
    """Write one segment; returns its number of documents."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    parts_code, parts_doc, parts_tf, lengths = [], [], [], []
    pending: list[Paragraph] = []

    def flush() -> None:
        if not pending:
            return
        first = len(rows) - len(pending)
        codes, docs = term_codes([index_text(p) for p in pending])
        lengths.append(np.bincount(docs, minlength=len(pending)))
        # Count each (document, term) pair: codes are below 2**42.
        pairs, counts = np.unique(docs * (1 << 42) + codes, return_counts=True)
        parts_doc.append((pairs >> 42) + first)
        parts_code.append(pairs & ((1 << 42) - 1))
        parts_tf.append(counts)
        pending.clear()

    for p in paragraphs:
        rows.append(asdict(p))
        pending.append(p)
        if len(pending) == batch:
            flush()
    flush()
    code = np.concatenate(parts_code) if parts_code else np.zeros(0, np.int64)
    doc = np.concatenate(parts_doc) if parts_doc else np.zeros(0, np.int64)
    tf = np.concatenate(parts_tf) if parts_tf else np.zeros(0, np.int64)
    order = np.lexsort((doc, code))  # by term, then document
    code, doc, tf = code[order], doc[order], tf[order]
    uniq, starts = np.unique(code, return_index=True)
    offsets = np.append(starts, len(code)).astype(np.int64)
    np.save(directory / "codes.npy", uniq.astype(np.int64))
    np.save(directory / "offsets.npy", offsets)
    np.save(directory / "doc_ids.npy", doc.astype(np.int32))
    np.save(directory / "tfs.npy", np.minimum(tf, np.iinfo(np.uint16).max).astype(np.uint16))
    np.save(directory / "doc_len.npy", (np.concatenate(lengths) if lengths else np.zeros(0)).astype(np.int32))
    np.save(directory / "df.npy", np.diff(offsets))
    table = pa.Table.from_pylist(rows, schema=pa.schema([
        ("article_id", pa.int64()), ("paragraph_id", pa.int64()), ("title", pa.string()),
        ("section", pa.string()), ("text", pa.string())]))
    with pa.OSFile(str(directory / "paragraphs.arrow"), "wb") as f, ipc.new_file(f, table.schema) as w:
        w.write_table(table)
    return len(rows)


def finish_index(directory: str | Path, segments: Sequence[str]) -> None:
    """Write the corpus-wide statistics over the given segment directories
    (nothing to do if they were written for these segments already)."""
    directory = Path(directory)
    meta = directory / "index.json"
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8"))["segments"] == list(segments):
        return
    codes = [np.load(directory / s / "codes.npy") for s in segments]
    dfs = [np.load(directory / s / "df.npy") for s in segments]
    all_codes = np.concatenate(codes) if codes else np.zeros(0, np.int64)
    all_dfs = np.concatenate(dfs) if dfs else np.zeros(0, np.int64)
    uniq, inverse = np.unique(all_codes, return_inverse=True)
    np.save(directory / "codes.npy", uniq)
    np.save(directory / "df.npy", np.bincount(inverse, weights=all_dfs, minlength=len(uniq)).astype(np.int64))
    sizes = [int(np.load(directory / s / "doc_len.npy", mmap_mode="r").shape[0]) for s in segments]
    total_len = sum(int(np.load(directory / s / "doc_len.npy").sum(dtype=np.int64)) for s in segments)
    (directory / "index.json").write_text(json.dumps({
        "segments": list(segments), "sizes": sizes, "num_docs": sum(sizes),
        "avgdl": total_len / max(sum(sizes), 1), "k1": 1.2, "b": 0.75}, indent=1), encoding="utf-8")


class ShardedIndex:
    """Search over the segments of a directory written by build_segment +
    finish_index; search(query, k) returns (Paragraph, score) like
    ParagraphIndex.search."""

    def __init__(self, directory: str | Path):
        directory = Path(directory)
        meta = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        self.k1, self.b, self.avgdl = meta["k1"], meta["b"], meta["avgdl"]
        self.num_docs = meta["num_docs"]
        self.segments = [_Segment(directory / s) for s in meta["segments"]]
        self.firsts = np.cumsum([0] + meta["sizes"][:-1]).tolist()
        self.codes = np.load(directory / "codes.npy", mmap_mode="r")
        self.df = np.load(directory / "df.npy", mmap_mode="r")

    def _df(self, code: int) -> int:
        i = int(np.searchsorted(self.codes, code))
        return int(self.df[i]) if i < len(self.codes) and self.codes[i] == code else 0

    def idf(self, df: int) -> float:
        return float(np.log1p((self.num_docs - df + 0.5) / (df + 0.5)))

    def scored(self, query: str, k: int) -> list[tuple[int, float]]:
        """The k best (global doc id, score), best first, ties to the lower id."""
        terms = [(c, self._df(c)) for c in query_codes(query)]
        terms = [(c, self.idf(df)) for c, df in terms if df]
        found: list[tuple[float, int]] = []
        for seg, first in zip(self.segments, self.firsts):
            scores = np.zeros(len(seg.doc_len), dtype=np.float64)
            norm = None
            for code, idf in terms:
                docs, tf = seg.postings(code)
                if not len(docs):
                    continue
                if norm is None:
                    norm = self.k1 * (1 - self.b + self.b * np.asarray(seg.doc_len) / self.avgdl)
                tf = tf.astype(np.float64)
                scores[docs] += idf * tf * (self.k1 + 1) / (tf + norm[docs])
            hits = np.flatnonzero(scores > 0)
            if len(hits) > k:
                cutoff = np.partition(scores[hits], len(hits) - k)[len(hits) - k]
                hits = hits[scores[hits] >= cutoff]
            found += [(-float(scores[d]), first + int(d)) for d in hits]
        return [(d, -s) for s, d in sorted(found)[:k]]

    def paragraph(self, doc: int) -> Paragraph:
        seg = int(np.searchsorted(self.firsts, doc, side="right")) - 1
        row = self.segments[seg].paragraphs.slice(doc - self.firsts[seg], 1).to_pylist()[0]
        return Paragraph(**row)

    def search(self, query: str, k: int = 5) -> list[tuple[Paragraph, float]]:
        return [(self.paragraph(d), s) for d, s in self.scored(query, k)]
