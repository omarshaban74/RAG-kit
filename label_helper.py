"""
label_helper.py
----------------
Retrieval metrics (precision@k, recall@k, MRR) need to know which chunks
are ACTUALLY correct for each test query — that's not something code can
determine on its own, it requires a human to read your IFRC PDF content
and judge relevance.

This script surfaces the top 10 candidate chunks per success-case test
query (at a low similarity threshold, so you see more options than the
live app would normally retrieve) so you can pick which ones are correct.

Run:
    python label_helper.py

Then open ground_truth.json and fill in the relevant chunk_id(s) for
each query, based on what you see printed here.
"""
import json
from rag_engine import retrieve_chunks

# Only success-case queries need ground truth — refusal cases (out-of-scope
# queries) don't have a "correct chunk" by definition.
QUERIES_TO_LABEL = [
    "How do I treat a severe burn?",
    "What are the steps for CPR on an unresponsive adult with abnormal breathing?",
    "How do I assist someone having an asthma attack?",
]

CANDIDATES_PER_QUERY = 10
LOW_THRESHOLD = 0.3  # deliberately low, to surface more candidates than the live app would


def main():
    ground_truth_template = {}

    for query in QUERIES_TO_LABEL:
        print("=" * 70)
        print(f"QUERY: {query}")
        print("=" * 70)

        candidates = retrieve_chunks(query, threshold=LOW_THRESHOLD, limit=CANDIDATES_PER_QUERY)

        if not candidates:
            print("  (no candidates found — check your Supabase table has data)")

        for i, c in enumerate(candidates, 1):
            meta = c.get("metadata", {})
            snippet = c.get("text", "")[:150].replace("\n", " ")
            print(f"\n  [{i}] chunk_id: {meta.get('chunk_id')}")
            print(f"      section: {meta.get('section')}  |  page: {meta.get('page_number')}  |  similarity: {c.get('similarity', 0):.3f}")
            print(f"      text: {snippet}...")

        print()
        ground_truth_template[query] = []

    with open("ground_truth.json", "w") as f:
        json.dump(ground_truth_template, f, indent=2)

    print("\n" + "=" * 70)
    print("A template ground_truth.json has been created (or overwritten) with empty lists.")
    print("Open it now and fill in the chunk_id(s) from above that correctly")
    print("answer each query, e.g.:")
    print('  "How do I treat a severe burn?": ["chunk_0412", "chunk_0413"]')
    print("=" * 70)


if __name__ == "__main__":
    main()