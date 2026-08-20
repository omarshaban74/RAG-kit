import os
import json
from groq import Groq
from dotenv import load_dotenv
from rag_engine import retrieve_chunks
import time

load_dotenv()

groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
EVAL_MODEL_ID = "openai/gpt-oss-120b" 

QUERIES_TO_LABEL = [
    "How do I treat a severe burn?",
    "What are the steps for CPR on an unresponsive adult with abnormal breathing?",
    "How do I assist someone having an asthma attack?"
]

CANDIDATES_PER_QUERY = 10
LOW_THRESHOLD = 0.3  

LABELING_PROMPT = """You are an expert clinical data annotator.
Determine if the provided text chunk contains the correct medical instructions to answer the query.

Query: "{query}"
Text Chunk: "{chunk_text}"

Does this text explicitly contain the medical steps needed to answer the query?
Respond with ONLY a valid JSON object in this exact format:
{{"is_relevant": true}} OR {{"is_relevant": false}}
"""

def auto_generate_ground_truth():
    print("=" * 60)
    print("🤖 RUNNING AUTOMATED GROUND TRUTH GENERATION (LLM-as-Annotator)")
    print("=" * 60)

    ground_truth = {}

    for query in QUERIES_TO_LABEL:
        print(f"\nAnalyzing chunks for: '{query}'")
        candidates = retrieve_chunks(query, threshold=LOW_THRESHOLD, limit=CANDIDATES_PER_QUERY)
        
        relevant_ids = []
        
        for i, c in enumerate(candidates, 1):
            chunk_id = c["metadata"]["chunk_id"]
            chunk_text = c["text"]
            
            prompt = LABELING_PROMPT.format(query=query, chunk_text=chunk_text)
            
            try:
                response = groq_client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": "You are a strict data annotator. Output valid JSON only."},
                        {"role": "user", "content": prompt}
                    ],
                    model=EVAL_MODEL_ID,
                    temperature=0.0,
                    response_format={"type": "json_object"}
                )
                
                result = json.loads(response.choices[0].message.content)
                if result.get("is_relevant") is True:
                    relevant_ids.append(chunk_id)
                    print(f"  ✅ [MATCH] {chunk_id} contains the answer.")
                else:
                    print(f"  ❌ [SKIP] {chunk_id}")
                    
            except Exception as e:
                print(f"  ⚠️ Error processing {chunk_id}: {e}")
                
            time.sleep(3) # Throttle to avoid Groq rate limits
            
        ground_truth[query] = relevant_ids
        print(f"-> Saved {len(relevant_ids)} relevant chunks for this query.")

    with open("ground_truth.json", "w") as f:
        json.dump(ground_truth, f, indent=2)

    print("\n" + "=" * 60)
    print("🎯 GROUND TRUTH GENERATION COMPLETE!")
    print("Saved to ground_truth.json. You can now run evaluate.py to get your IR metrics.")
    print("=" * 60)

if __name__ == "__main__":
    auto_generate_ground_truth()