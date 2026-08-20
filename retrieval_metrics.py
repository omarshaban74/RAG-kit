"""
retrieval_metrics.py
---------------------
Standard IR metrics for evaluating retrieval quality — separate from the
LLM-judge score in evaluate.py, which only evaluates the final generated
answer, not whether the right chunks were retrieved in the first place.
"""


def precision_at_k(retrieved_ids, relevant_ids, k):
    """Of the top-k retrieved chunks, what fraction are actually relevant?"""
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / len(top_k)


def recall_at_k(retrieved_ids, relevant_ids, k):
    """Of all the relevant chunks that exist, what fraction did we find in the top-k?"""
    if not relevant_ids:
        return None  # undefined without ground truth
    top_k = retrieved_ids[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return hits / len(relevant_ids)


def mean_reciprocal_rank(retrieved_ids, relevant_ids):
    """1 / (rank of the first relevant chunk). 0 if none of the retrieved chunks are relevant."""
    for i, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / i
    return 0.0