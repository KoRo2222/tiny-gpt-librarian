"""Evaluate search-read-answer against an index of all of Wikipedia
(build_full_index.py):

* auto-wiki-qa test questions about the articles of --articles (the shard
  the smaller index covers, so the numbers compare with eval_e2e.py), with
  the model's own query and with the question as the query;
* JSQuAD dev without its paragraph (--jsquad): the model searches and
  answers, the open-book setting the bot is for.

    python scripts/eval_full.py --model runs/sft_jsquad/checkpoint.pt --tokenizer data/tokenizer.json \\
        --index index_full --qa raw/qa --articles raw/jawiki/train-00021-of-00022.parquet \\
        --jsquad valid-v1.3.json --out-json full_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from webbot.eval import evaluate_jsquad_open, load_jsquad  # noqa: E402
from webbot.retrieval import load_qa  # noqa: E402
from webbot.retrieval.sharded import ShardedIndex  # noqa: E402
from webbot.sft import split_of  # noqa: E402
from webbot.sft.agent import evaluate_end_to_end  # noqa: E402
from webbot.tokenizer import BPETokenizer  # noqa: E402
from webbot.train import load_model  # noqa: E402


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--index", required=True, help="a build_full_index.py directory")
    ap.add_argument("--qa", default=None, help="directory of auto-wiki-qa parquet files")
    ap.add_argument("--articles", default=None, help="jawiki parquet whose articles' questions to ask")
    ap.add_argument("--jsquad", default=None, help="JSQuAD dev json")
    ap.add_argument("--limit", type=int, default=None, help="questions per evaluation")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    model, tok = load_model(args.model), BPETokenizer.load(args.tokenizer)
    index = ShardedIndex(args.index)
    print(f"index: {index.num_docs:,} paragraphs in {len(index.segments)} segments", flush=True)
    results: dict = {"model": str(args.model), "index_paragraphs": index.num_docs}

    def run(name, fn):
        t = time.perf_counter()
        r = fn()
        n = r.pop("questions")
        results[name] = {**r, "questions": n, "seconds_per_question": (time.perf_counter() - t) / max(n, 1)}
        print(f"[{name}] " + ", ".join(f"{k} {v:.1%}" for k, v in r.items()) + f" ({n} questions)", flush=True)

    if args.qa and args.articles:
        articles = set(pq.read_table(args.articles, columns=["id"]).column("id").to_pylist())
        qas = [qa for qa in load_qa(sorted(Path(args.qa).glob("*.parquet")), articles)
               if split_of(qa.article_id) == "test"][: args.limit]
        for name, own in (("auto-wiki-qa, model query", True), ("auto-wiki-qa, question as query", False)):
            run(name, lambda own=own: {**evaluate_end_to_end(model, tok, index, qas, use_model_query=own, log=print),
                                       "questions": len(qas)})
    if args.jsquad:
        items = load_jsquad(args.jsquad)[: args.limit]
        run("JSQuAD open, model query",
            lambda: {**evaluate_jsquad_open(model, tok, index, items, log=print), "questions": len(items)})
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
