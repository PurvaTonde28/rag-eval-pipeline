# python -m evaluation.retrieval_eval

from dotenv import load_dotenv
load_dotenv()

import json
from retriever import search


def load_eval_set(path="eval/eval_set.jsonl"):
    items = []
    with open(path, encoding="utf-8-sig") as f:   # utf-8-sig strips a BOM if present, harmless if not
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def normalize_pages(page_field):
    """Handles both a single page (int) and multiple pages (list)."""
    if isinstance(page_field, list):
        return set(page_field)
    return {page_field}

def eval_retrieval(collection_name, eval_set, k=5):
    results = []
    for item in eval_set:
        hits = search(item["question"], collection_name=collection_name, k=k)
        retrieved_pages = {
            m["page"] for m in hits["metadatas"][0] if m["source"] == item["source"]
        }
        ground_truth_pages = normalize_pages(item["page"])
        found = ground_truth_pages & retrieved_pages

        results.append({
            **item,
            "hit": len(found) > 0,                       # at least one relevant page retrieved
            "recall": len(found) / len(ground_truth_pages),  # fraction of relevant pages retrieved
            "retrieved_pages": sorted(retrieved_pages),
        })
    return results

if __name__ == "__main__":
    eval_set = load_eval_set()
    single_page = [q for q in eval_set if not isinstance(q["page"], list)]
    multi_page = [q for q in eval_set if isinstance(q["page"], list)]

    for collection_name in ["fixed_size_chunking", "large_chunking", "semantic_chunking"]:
        print(f"\n=== {collection_name} ===")

        r1 = eval_retrieval(collection_name, single_page, k=5)
        hits1 = sum(r["hit"] for r in r1)
        print(f"Single-page (n={len(r1)}): hit@5 = {hits1}/{len(r1)} = {hits1/len(r1):.1%}")

        r2 = eval_retrieval(collection_name, multi_page, k=5)
        avg_recall = sum(r["recall"] for r in r2) / len(r2)
        full_hits2 = sum(r["recall"] == 1.0 for r in r2)
        print(f"Multi-page (n={len(r2)}): avg recall@5 = {avg_recall:.1%}, fully-retrieved = {full_hits2}/{len(r2)}")