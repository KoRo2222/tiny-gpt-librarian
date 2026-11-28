import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from webbot.data.jawiki import Paragraph
from webbot.retrieval import BM25Index, char_bigrams, index_text
from webbot.retrieval.sharded import SHIFT, SINGLE, ShardedIndex, build_segment, finish_index, term_codes


def _decode(code):
    a, b = code >> SHIFT, code & SINGLE
    return chr(a) if b == SINGLE else chr(a) + chr(b)


def _random_text(rng):
    pieces = ["東京", "の", "天気", "ＡＢＣ", "ｶﾀｶﾅ", "x", " ", "　", "\t", "\x1c", "\n", "山", "川", "123", "①"]
    return "".join(rng.choice(pieces) for _ in range(rng.randint(0, 12)))


def test_term_codes_are_char_bigrams():
    rng = random.Random(0)
    for _ in range(300):
        texts = [_random_text(rng) for _ in range(rng.randint(1, 4))]
        codes, docs = term_codes(texts)
        got = [[] for _ in texts]
        for c, d in zip(codes.tolist(), docs.tolist()):
            got[d].append(_decode(c))
        assert got == [char_bigrams(t) for t in texts]


def _corpus(rng, n):
    words = ["東京", "京都", "の", "天気", "山", "川", "は", "晴れ", "雨", "Ａ", "b"]
    return [Paragraph(i, 0, rng.choice(words), rng.choice([None, "歴史"]),
                      "".join(rng.choice(words + [" "]) for _ in range(rng.randint(1, 15)))) for i in range(n)]


def _sharded(tmp_path, paragraphs, cuts):
    names, start = [], 0
    for i, stop in enumerate(list(cuts) + [len(paragraphs)]):
        build_segment(paragraphs[start:stop], tmp_path / f"s{i}", batch=7)
        names.append(f"s{i}")
        start = stop
    finish_index(tmp_path, names)
    return ShardedIndex(tmp_path)


@pytest.mark.parametrize("cuts", [(), (10,), (5, 23)])
def test_same_scores_and_ranking_as_one_bm25_index(tmp_path, cuts):
    rng = random.Random(len(cuts))
    paragraphs = _corpus(rng, 40) + _corpus(rng, 5)  # repeats: exact ties
    reference = BM25Index().build(index_text(p) for p in paragraphs)
    index = _sharded(tmp_path, paragraphs, cuts)
    assert index.num_docs == len(paragraphs)
    for _ in range(60):
        query = "".join(rng.choice(["東京", "の天気", "山川", "雨", "Ａ", " ", "zz"]) for _ in range(rng.randint(1, 4)))
        for k in (1, 3, 10, 100):
            assert index.scored(query, k) == reference.search(query, k)
    d = reference.search("東京の天気", 1)[0][0]
    (para, _), = index.search("東京の天気", 1)
    assert para == paragraphs[d]


def test_unknown_or_empty_queries_find_nothing(tmp_path):
    index = _sharded(tmp_path, _corpus(random.Random(0), 10), (4,))
    assert index.search("ゼロ") == [] and index.search("") == []


def test_corpus_statistics_add_up_over_segments(tmp_path):
    paragraphs = _corpus(random.Random(1), 30)
    index = _sharded(tmp_path, paragraphs, (8, 20))
    reference = BM25Index().build(index_text(p) for p in paragraphs)
    assert index.avgdl == pytest.approx(reference.doc_len.mean())
    assert sorted(np.asarray(index.df).tolist()) == sorted(np.diff(reference.offsets).tolist())


def test_build_script_cuts_shards_into_segments_and_resumes(tmp_path, capsys):
    import importlib.util

    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("build_full_index", root / "scripts" / "build_full_index.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    paragraph = pa.struct([("paragraph_id", pa.int64()), ("tag", pa.string()), ("text", pa.string()), ("title", pa.string())])
    schema = pa.schema([("id", pa.int64()), ("title", pa.string()), ("paragraphs", pa.list_(paragraph)),
                        ("is_disambiguation_page", pa.bool_())])
    raw = tmp_path / "raw"
    raw.mkdir()
    texts = [f"記事{i}は東京の話。" for i in range(9)]
    for shard, ids in (("a", range(0, 5)), ("b", range(5, 9))):
        rows = [{"id": i, "title": f"記事{i}", "is_disambiguation_page": False,
                 "paragraphs": [{"paragraph_id": 0, "tag": "p", "text": texts[i], "title": None}]} for i in ids]
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), raw / f"{shard}.parquet")
    args = ["--raw", str(raw), "--out", str(tmp_path / "idx"), "--segment-size", "2"]
    script.main(args)
    index = ShardedIndex(tmp_path / "idx")
    assert len(index.segments) == 3 + 2 and index.num_docs == 9  # 5 -> 2+2+1, 4 -> 2+2
    assert [index.paragraph(i).text for i in range(9)] == texts
    reference = BM25Index().build(f"記事{i} {t}" for i, t in enumerate(texts))
    assert index.scored("記事7は", 9) == reference.search("記事7は", 9)
    script.main(args)  # again: nothing rebuilt
    assert capsys.readouterr().out.count("already built") == 2
