"""
Score Margin on a fixed question set.

  python run_eval.py             # retrieval only: no LLM, no API key
  python run_eval.py --answers   # also generate and score answers

Uses the app's own code and .env settings, with a throwaway index.
Automatic answer scoring only checks for key facts, so read results.json too.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("MARGIN_BACKEND", os.path.join(HERE, "..", "backend")))
os.environ["CHROMA_DIR"] = tempfile.mkdtemp()

import config  # noqa: E402
from ingest import DocumentStore  # noqa: E402
from rag import RAGPipeline  # noqa: E402

REFUSAL = re.compile(
    r"don.?t know|do not know|not (contained|mentioned|provided|specified|found|covered|included|stated|addressed)"
    r"|no (information|mention)|(does|do|did)(n.t| not) (contain|mention|provide|specify|cover|include|state|address)"
    r"|(couldn.t|could not|can.?t|cannot) (find|answer)|unable to", re.I)


def score_answer(q, answer):
    if q["type"] == "not_in_documents":
        return bool(REFUSAL.search(answer))
    return all(re.search(p, answer, re.I) for p in q["expect"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()

    with open(os.path.join(HERE, "questions.json"), encoding="utf-8") as f:
        questions = json.load(f)
    store = DocumentStore()
    docs = os.path.join(HERE, "docs")
    for name in sorted(os.listdir(docs)):
        store.add_document(os.path.join(docs, name), name)
    pipeline = RAGPipeline(store)

    rows = []
    for q in questions:
        hits = store.search(q["question"], max(10, config.TOP_K))
        row = {"id": q["id"], "type": q["type"], "question": q["question"], "key": q["key"],
               "top_score": hits[0]["score"], "retrieved": [h["source"] for h in hits[:config.TOP_K]]}
        if q["type"] == "answerable":
            row["evidence_rank"] = next(
                (i for i, h in enumerate(hits, 1)
                 if h["source"] == q["doc"] and q["evidence"] in h["text"]), None)
        if args.answers:
            t = time.time()
            row["answer"] = pipeline.answer(q["question"])["answer"]
            row["seconds"] = round(time.time() - t, 1)
            row["auto_correct"] = score_answer(q, row["answer"])
            print(q["id"], row["auto_correct"], row["seconds"], flush=True)
        rows.append(row)

    ranks = [r["evidence_rank"] for r in rows if r["type"] == "answerable"]
    n = len(ranks)
    k = config.TOP_K
    summary = {
        "settings": {"chunk": config.CHUNK_SIZE, "overlap": config.CHUNK_OVERLAP, "k": k,
                     "embedding": config.EMBEDDING_MODEL, **store.stats()},
        f"recall@{k}": f"{sum(1 for r in ranks if r and r <= k)}/{n}",
        "recall@1": f"{sum(1 for r in ranks if r == 1)}/{n}",
        "recall@10": f"{sum(1 for r in ranks if r)}/{n}",
    }
    if args.answers:
        summary["model"] = f"{config.LLM_PROVIDER}/{config.LLM_MODEL}"
        for kind in ("answerable", "not_in_documents"):
            s = [r["auto_correct"] for r in rows if r["type"] == kind]
            summary[f"auto_{kind}"] = f"{sum(s)}/{len(s)}"
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
