import os
import json
from dotenv import load_dotenv
from groq import Groq
from supabase import create_client, Client
from sentence_transformers import SentenceTransformer

load_dotenv()

# Initialize clients and embedding model
supabase: Client = create_client(
    os.environ.get("SUPABASE_URL"),
    os.environ.get("SUPABASE_KEY")
)
groq = Groq(api_key=os.environ.get("GROQ_API_KEY"))
embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")

MODEL_ID = "openai/gpt-oss-120b"

def retrieve_chunks(query: str, threshold: float = 0.5, limit: int = 3) -> list:
    """Embeds the query and performs vector search in Supabase."""
    query_embedding = embedder.encode(query).tolist()
    response = supabase.rpc("match_chunks", {
        "query_embedding": query_embedding,
        "match_threshold": threshold,
        "match_count": limit
    }).execute()
    return response.data or []

def retrieve_context(query: str, threshold: float = 0.5, limit: int = 3) -> str:
    """Formats retrieved database chunks into a single context string."""
    chunks = retrieve_chunks(query, threshold=threshold, limit=limit)
    if not chunks:
        return ""
    
    context_blocks = []
    for c in chunks:
        meta = c.get("metadata", {})
        doc = meta.get("document_name", "Unknown Document")
        page = meta.get("page_number", "N/A")
        section = meta.get("section", "General")
        text = c.get("text", "").strip()
        context_blocks.append(f"[{doc} | Page {page} | Section: {section}]\n{text}")
    
    return "\n\n---\n\n".join(context_blocks)

def generate_first_aid_answer(query: str, target: str = "other", expertise: str = "normal") -> str:
    """
    Generates a medically grounded first-aid response.
    """
    context = retrieve_context(query)
    
    if not context:
        return json.dumps({
            "status": "refusal",
            "extracted_evidence": [],
            "recommendation": "Out of scope. No relevant first-aid guidelines found.",
            "citations": []
        })

    # Define perspective and physical logic gate
    if target.lower() == "self":
        perspective_rule = (
            "PERSPECTIVE & SAFETY (SELF-CARE):\n"
            "- The user is treating THEMSELVES.\n"
            "- Evaluate physical feasibility: If the procedure is physically impossible to perform on oneself "
            "(e.g., CPR, recovery position while unconscious, automated external defibrillation on oneself), "
            "you MUST refuse and set recommendation to: 'You cannot perform this procedure on yourself. IMMEDIATELY call emergency services and shout for help.'\n"
            "- If the procedure can be performed alone (e.g., cooling a burn, applying pressure to a cut), use second-person phrasing ('you', 'your')."
        )
    else:
        perspective_rule = (
            "PERSPECTIVE (HELPING OTHERS):\n"
            "- The user is assisting another person. Use third-person instructions ('help the person', 'their wound')."
        )

    # Correctly indented expertise block
    if expertise.lower() == "professional":
        tone = "You are speaking to a medical professional. Use exact clinical terminology, prioritize physiological vitals, and omit basic layman reassurance."
    else:
        tone = "You are speaking to a distressed layman. Use simple, accessible language, prioritize safety, and provide calm, easy-to-follow steps."

    system_prompt = f"""You are PulseRAG, a clinical first-aid assistant adhering strictly to IFRC guidelines.

INSTRUCTIONS:
1. INTENT RECOGNITION: Treat ANY statement describing an injury, symptom, or medical emergency as an urgent request for immediate first-aid guidance.
2. {perspective_rule}
3. TONE & EXPERTISE: {tone}
4. GROUNDING: Base your recommendation strictly on the provided Context. Do NOT use outside medical knowledge or assume unsupported treatments.
5. CITATIONS: Include document name, page number, and section in the citations array.
6. If the context does not contain relevant treatment steps, return status 'refusal'.

Output strictly in valid JSON format:
{{
  "status": "success" | "refusal",
  "extracted_evidence": ["exact evidence quotes from context"],
  "recommendation": "Step-by-step instructions.",
  "citations": ["Doc Name | Page X | Section Y"]
}}"""

    user_prompt = f"Context:\n{context}\n\nUser Input: {query}"

    response = groq.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        model=MODEL_ID,
        temperature=0.1,
        response_format={"type": "json_object"}
    )

    return response.choices[0].message.content