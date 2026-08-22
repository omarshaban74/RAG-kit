# PulseRAG 🩺🤖

PulseRAG is an AI-powered first-aid application designed to provide rapid, accurate, and medically grounded assistance during emergencies. Utilizing a decoupled architecture, it features a fast web interface and a robust AI backend powered by Retrieval-Augmented Generation (RAG).

## 🌟 Features

*   **Instant First-Aid Guidance:** Get step-by-step, numbered instructions for emergency medical situations.
*   **Voice & Text Input:** Users can type their queries or use the microphone for hands-free assistance (powered by local Whisper AI audio processing).
*   **Grounded in Medical Truth:** Utilizes RAG (Retrieval-Augmented Generation) backed by IFRC and WHO medical guidelines, ensuring the AI does not hallucinate dangerous advice.
*   **Decoupled Architecture:** High-speed edge frontend communicating with a high-performance containerized FastAPI backend.

## 🛠️ Technology Stack

*   **Frontend:** Vanilla HTML, CSS, JavaScript (Designed for Vercel/Netlify)
*   **Backend:** Python, FastAPI, Uvicorn (Designed for Dockerized hosting like Render/Hugging Face)
*   **AI & Audio Engine:** PyTorch, OpenAI Whisper
*   **Vector Database:** Supabase (PostgreSQL with `pgvector` & ChromaDB embeddings integration)
*   **LLM Inference:** Groq API (LPU-accelerated processing)

## 🚀 How to Run Locally

Because the project is separated into a frontend client and a backend server, you will need to run both environments simultaneously to test the full application locally.

### Prerequisites
*   **Python 3.10+** installed on your machine.
*   **Node.js** (optional, recommended for frontend local servers).
*   **FFmpeg** installed on your system (Strictly required for Whisper audio processing).
    *   *Windows:* Download from the official site and add to your system `PATH`.
    *   *Linux:* `sudo apt update && sudo apt install ffmpeg`

### 1. Backend Setup (`pulserag_backend`)

1. **Navigate to the backend directory:**
   ```bash
   cd pulserag_backend
   ```
2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   
   # Activate on Windows:
   .venv\Scripts\activate
   
   # Activate on Linux/Mac:
   source .venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Set up Environment Variables:**
   Create a `.env` file in the root of the `pulserag_backend` directory and add your secure API keys:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   SUPABASE_URL=your_supabase_url_here
   SUPABASE_KEY=your_supabase_anon_key_here
   ```
5. **Start the FastAPI server:**
   ```bash
   uvicorn main:app --reload
   ```
   *The backend API will now be listening on `http://127.0.0.1:8000`.*

### 2. Frontend Setup (`pulserag_Frontend`)

1. **Navigate to the frontend directory:**
   ```bash
   cd pulserag_Frontend
   ```
2. **Link to the Local Backend:**
   Open `index.html` (or your main JS file) and ensure the API URL variable is pointing to your local machine:
   ```javascript
   const API_URL = "http://127.0.0.1:8000";
   ```
3. **Run the Frontend:**
   You can either open `index.html` directly in your browser, or (highly recommended) use a local development server:
   ```bash
   npx serve .
   ```
   *Alternatively, use the "Live Server" extension in VS Code.*

## 👥 Project Credits
PulseRAG was developed as a university graduation project platform by Omar Shaban alongside team members Ahmed Mostafa, Mohamed Rabea Abouelnaga, Yara Ayman, Areej Hisham Hassan, Tarek Hatem Taha, Nada Abd Elazim Eid, Demiana Samir abdelnour, and Ibtisam Abdel Aleem.
