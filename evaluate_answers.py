"""Optional paid LLM calls; export answers for human faithfulness/relevance review."""
import argparse
import csv
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from geovision.retrieval import read_documents, Retriever
from geovision.assistant import answer_question

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",choices=["semantic","offline"],default="semantic")
    p.add_argument("--mode",choices=["vector","bm25","hybrid"],default="hybrid")
    p.add_argument("--confirm-api-cost",action="store_true",help="Allow up to 10 generation requests.")
    args=p.parse_args()
    if not args.confirm_api_cost:
        p.error("Use --confirm-api-cost to allow API calls.")
    load_dotenv(ROOT/".env")
    key=os.getenv("OPENAI_API_KEY")
    if not key: p.error("Set OPENAI_API_KEY in .env.")
    questions=json.loads((ROOT/"evaluation/questions.json").read_text(encoding="utf-8"))
    index=Retriever(read_documents(ROOT/"knowledge"),backend=args.backend)
    rows=[]
    for item in questions:
        chunks=index.search(item["question"],args.mode,5)
        answer=answer_question(item["question"],chunks,api_key=key,model=os.getenv("OPENAI_MODEL","gpt-4.1-mini"))
        rows.append({"question":item["question"],"reference_answer":item["reference"],"answer":answer.text,
                     "valid_cited_generation":answer.generated,"insufficient":answer.insufficient,
                     "retrieved_evidence": "\n\n".join(f"[S{i}] {c.source} page {c.page}: {c.text}" for i,c in enumerate(chunks,1)),
                     "faithfulness_0_to_2":"","relevance_0_to_2":"","review_notes":""})
    out=ROOT/"outputs"/f"answer_review_{args.backend}_{args.mode}.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(f"Saved {out}; manually score against excerpts and reference answer. No automatic quality score claimed.")

if __name__=="__main__": main()
