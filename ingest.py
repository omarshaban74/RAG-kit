import fitz  # PyMuPDF
import re
from supabase import create_client
import os
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import time
import numpy as np

load_dotenv()
# Local embedding model — no API calls, no rate limits, runs on your machine
embedding_model = SentenceTransformer("BAAI/bge-base-en-v1.5")
# Update this to your actual IFRC PDF path
PDF_PATH = "data/IFRC International First Aid, Resuscitation and Education Guidelines 2025.pdf"

# ALL headers so the parser knows exactly where it is in the document
SECTION_HEADERS = [
    "TOPIC INDEX", 
    "INTRODUCTION", 
    "Process to develop the 2025 Guidelines", 
    "CONTEXTUALIZING FIRST AID AND FIRST AID EDUCATION", 
    "Evidence to action", 
    "Understanding contexts for first aid care and first aid education", 
    "First aid across the urban–remote continuum", 
    "Workplace", 
    "Disaster", 
    "Conflict", 
    "Migration", 
    "Epidemic and health crises", 
    "FIRST AID EDUCATION", 
    "Motivation to learn first aid", 
    "First aid education for children", 
    "Online and blended learning", 
    "Mass social media", 
    "Feedback devices for education", 
    "Peer learning", 
    "Video facilitated learning", 
    "Refresh and retrain", 
    "FIRST AID", 
    "GENERAL APPROACH", 
    "General approach", 
    "Psychological first aid", 
    "Hand hygiene", 
    "Oxygen administration", 
    "RESUSCITATION", 
    "Unresponsive and breathing normally", 
    "Unresponsive and abnormal breathing (adolescent and adult)", 
    "Unresponsive and abnormal breathing (baby and child)", 
    "Unresponsive and abnormal breathing when a defibrillator is available", 
    "Unresponsive and abnormal breathing with suspected opioid overdose", 
    "Drowning", 
    "BREATHING PROBLEMS", 
    "Breathing difficulties", 
    "Choking", 
    "Asthma attack", 
    "Croup", 
    "TRAUMA", 
    "Severe bleeding", 
    "Chest and abdomen injuries", 
    "Amputation", 
    "Cuts and grazes", 
    "Dental avulsion", 
    "Friction blisters", 
    "Burns", 
    "Flash eye"
]

# The headers we will SKIP to ensure the RAG only retrieves actionable medical steps
EXCLUDED_HEADERS = [
    "TOPIC INDEX", 
    "INTRODUCTION", 
    "Process to develop the 2025 Guidelines", 
    "CONTEXTUALIZING FIRST AID AND FIRST AID EDUCATION", 
    "Evidence to action", 
    "Understanding contexts for first aid care and first aid education", 
    "First aid across the urban–remote continuum", 
    "Workplace", 
    "Disaster", 
    "Conflict", 
    "Migration", 
    "Epidemic and health crises", 
    "FIRST AID EDUCATION", 
    "Motivation to learn first aid", 
    "First aid education for children", 
    "Online and blended learning", 
    "Mass social media", 
    "Feedback devices for education", 
    "Peer learning", 
    "Video facilitated learning", 
    "Refresh and retrain"
]

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()   

def detect_section(text, current_section):
    lines = text.split('\n')
    for line in lines:
        clean_line = line.strip().lower()
        # Skip empty lines or long paragraphs (headers are usually short)
        if not clean_line or len(clean_line) > 60:
            continue 
            
        for header in SECTION_HEADERS:
            # Use 'in' to catch headers even if there are numbers/spaces attached
            if header.lower() in clean_line:
                return header
    return current_section

def create_chunk_from_words(words, chunk_size=400, overlap=50):
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk_words = words[i:i + chunk_size]
        if len(chunk_words) >= 20:
            chunks.append(" ".join(chunk_words))
    return chunks

def build_vector_store(pdf_path):
    doc = fitz.open(pdf_path)
    all_chunks = []
    chunk_counter = 0
    current_section = "Front Matter"

    # THE FIX: Start at page index 10 (Page 11) to skip the Table of Contents trap!
    for page_num in range(10, len(doc)): 
        page = doc.load_page(page_num)
        raw_text = page.get_text("text", sort=True) 
        
        current_section = detect_section(raw_text, current_section)
        
        # FILTERING LOGIC: Skip this page/chunk if it's in the teaching sections
        if current_section in EXCLUDED_HEADERS:
            continue
            
        cleaned_text = clean_text(raw_text)
        words = cleaned_text.split()
        
        page_chunks = create_chunk_from_words(words, chunk_size=400, overlap=50)

        for chunk_text in page_chunks:
            chunk_id = f"chunk_{chunk_counter:04d}"
            metadata = {
                "document_name": "IFRC International First Aid",
                "page_number": page_num + 1,
                "section": current_section,
                "chunk_id": chunk_id
            }

            all_chunks.append({
                "text": chunk_text,
                "metadata": metadata,
                "id": chunk_id
            })
            chunk_counter += 1
            
    doc.close()
    from collections import Counter
    section_counts = Counter([chunk["metadata"]["section"] for chunk in all_chunks])
    print("\n📊 Chunk Breakdown by Section:")
    for section, count in section_counts.most_common():
        print(f"- {section}: {count} chunks")
        
    print(f"\nExtracted a total of {len(all_chunks)} actionable chunks.")# ... [rest of the database insertion code remains exactly the same]
    print(f"Extracted a total of {len(all_chunks)} actionable first-aid chunks (teaching materials skipped).")       

    supabase = create_client(os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_KEY"))

    # 2. Define the embedding function using a local model — no API, no rate limits
    def get_embedding(text):
        # normalize_embeddings=True gives L2-normalized vectors, ideal for cosine similarity
        vec = embedding_model.encode(text, normalize_embeddings=True)
        return vec.tolist()

    # 3. Process and Insert (resumable — skip chunks already in Supabase)
    print("Checking for already-uploaded chunks...")
    existing_ids = set()
    page_start = 0
    page_size = 1000
    while True:
        res = supabase.table("first_aid_content").select("metadata").range(page_start, page_start + page_size - 1).execute()
        rows = res.data
        if not rows:
            break
        for row in rows:
            cid = row.get("metadata", {}).get("chunk_id")
            if cid:
                existing_ids.add(cid)
        if len(rows) < page_size:
            break
        page_start += page_size
    print(f"Found {len(existing_ids)} chunks already uploaded — will skip those.")

    print("Uploading chunks to Supabase...")
    total = len(all_chunks)
    for idx, chunk in enumerate(all_chunks, 1):
        if chunk["id"] in existing_ids:
            continue

        # Generate the vector for this specific chunk (local model — no rate limit)
        embedding_vector = get_embedding(chunk["text"])
        
        # Prepare the record
        data = {
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "embedding": embedding_vector
        }
        
        # Upload to Supabase
        supabase.table("first_aid_content").insert(data).execute()

        if idx % 10 == 0 or idx == total:
            print(f"  {idx}/{total} chunks uploaded")
        
    print("Success! All chunks uploaded to Supabase.")

if __name__ == "__main__":
    build_vector_store(PDF_PATH)