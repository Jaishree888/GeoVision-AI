"""Compare vector, BM25 and hybrid retrieval against labeled PDF pages."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from geovision.retrieval import read_documents, Retriever

ROOT=Path(__file__).resolve().parent
SOURCE="CNV-MUNet-paper.pdf"


def score(question, retrieved):
    relevant={(SOURCE,p) for p in question["pages"]}
    seen={(c.source,c.page) for c in retrieved}
    ranks=[i for i,c in enumerate(retrieved,1) if (c.source,c.page) in relevant]
    return {"hit": int(bool(ranks)), "recall":len(seen & relevant)/len(relevant), "rr":1/ranks[0] if ranks else 0}


def evaluate(backend="offline", k=5):
    q=json.loads((ROOT/"evaluation/questions.json").read_text(encoding="utf-8"))
    t=perf_counter()
    retriever=Retriever(read_documents(ROOT/"knowledge"),backend=backend)
    build_ms=(perf_counter()-t)*1000
    rows=[]
    for mode in ("vector","bm25","hybrid"):
        for item in q:
            t=perf_counter()
            results=retriever.search(item["question"],mode,k)
            ms=(perf_counter()-t)*1000
            rows.append({"backend":backend,"mode":mode,"question":item["question"],**score(item,results),"latency_ms":round(ms,3),
                         "retrieved_pages":"; ".join(f"{c.source}:p{c.page}" for c in results)})
    summary={}
    for mode in ("vector","bm25","hybrid"):
        subset=[r for r in rows if r["mode"]==mode]
        summary[mode]={"hit_rate":round(mean(r["hit"] for r in subset),4),
                       "page_recall":round(mean(r["recall"] for r in subset),4),
                       "mrr":round(mean(r["rr"] for r in subset),4),
                       "mean_latency_ms":round(mean(r["latency_ms"] for r in subset),3)}
    return rows, {"backend":backend,"k":k,"queries":len(q),"index_build_ms":round(build_ms,2),"results":summary,
                  "note":"Small hand-labeled retrieval-only benchmark; page recall uses unique PDF pages, MRR uses chunk rank. Not generation faithfulness or segmentation accuracy."}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--backend",choices=["offline","semantic"],default="offline")
    p.add_argument("--k",type=int,default=5)
    p.add_argument("--out",type=Path,default=ROOT/"outputs")
    args=p.parse_args()
    if args.k<1: p.error("--k must be positive")
    rows,summary=evaluate(args.backend,args.k)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/f"retrieval_{args.backend}.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    with (args.out/f"retrieval_{args.backend}.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
