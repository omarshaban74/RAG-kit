import os
import json
import tempfile
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi.responses import HTMLResponse

# Import your core LLM logic
from rag_engine import generate_first_aid_answer

# --- 1. Load the Offline Audio Model ---
# This uses the official PyTorch whisper package.
# It will download the 'base.en' model to your cache on the first run.
import whisper

try:
    print("⏳ Loading offline Whisper model...")
    whisper_model = whisper.load_model("base.en")
    print("✅ Whisper model loaded successfully.")
except Exception as e:
    print(f"⚠️ Warning: Whisper model failed to load. {e}")
    whisper_model = None

# --- 2. Initialize FastAPI ---
app = FastAPI(
    title="PulseRAG API",
    description="Retrieval-augmented first-aid assistant API backed by IFRC guidelines, featuring offline STT.",
    version="1.1.0",
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 3. Pydantic Schemas ---
class AskRequest(BaseModel):
    query: str = Field(..., description="The user's medical query or emergency statement.")
    target: str = Field("other", description="'self' if treating oneself, 'other' if assisting someone else.")
    expertise: str = Field("normal", description="'professional' for medical staff, 'normal' for laymen.")

class AskResponse(BaseModel):
    answer: str
    resources: list[str]
    metrics: dict | None = None

# --- 4. Helper Functions ---
def get_system_metrics():
    """Reads benchmark metrics from eval_results.json if available."""
    results_path = Path("eval_results.json")
    if results_path.exists():
        try:
            data = json.loads(results_path.read_text(encoding="utf-8"))
            agg = data.get("aggregate_retrieval_metrics")
            if agg:
                return {
                    "precision_at_k": agg.get("avg_precision_at_k"),
                    "recall_at_k": agg.get("avg_recall_at_k"),
                    "mrr": agg.get("avg_mrr")
                }
        except Exception:
            pass
    return None

def clean_llm_json(raw: str) -> str:
    """Removes potential markdown wrapping from LLM output."""
    cleaned = raw.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()

# --- 5. API Routes ---
@app.get("/")
def health_check():
    return {
        "status": "ok", 
        "service": "pulserag-api", 
        "audio_engine_online": whisper_model is not None
    }

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if not request.query or not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    raw_response = generate_first_aid_answer(request.query, request.target, request.expertise)

    try:
        parsed = json.loads(clean_llm_json(raw_response))
    except json.JSONDecodeError:
        raise HTTPException(status_code=502, detail="Model returned invalid JSON format.")

    ui_answer = parsed.get("recommendation", "No instructions available.")
    ui_resources = parsed.get("citations", [])

    return AskResponse(
        answer=ui_answer,
        resources=ui_resources,
        metrics=get_system_metrics()
    )

@app.post("/ask-audio", response_model=AskResponse)
async def ask_audio(
    file: UploadFile = File(..., description="The audio file containing the user's voice query."),
    target: str = Form("other", description="'self' if treating oneself, 'other' if assisting someone else."),
    expertise: str = Form("normal", description="'professional' for medical staff, 'normal' for laymen.")
):
    if whisper_model is None:
        raise HTTPException(status_code=503, detail="Local audio engine is offline.")

    # 1. Save the uploaded audio to a temporary local file
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(await file.read())
            tmp_path = tmp_file.name
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to save temporary audio file.")

    try:
        # 2. Run the offline PyTorch Whisper transcription
        print(f"🎧 Transcribing local file: {tmp_path}")
        result = whisper_model.transcribe(tmp_path)
        user_query = result.get("text", "").strip()
        
        print(f"🎤 Voice successfully transcribed to: '{user_query}'")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Local Speech-to-text failed: {str(e)}")
    finally:
        # 3. Clean up the temporary file from the hard drive
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if not user_query:
        raise HTTPException(status_code=400, detail="Could not understand the audio.")

    # 4. Pass the transcribed text through the RAG engine
    raw_response = generate_first_aid_answer(user_query, target, expertise)

    try:
        parsed = json.loads(clean_llm_json(raw_response))
    except json.JSONDecodeError:
        raise HTTPException(status_code=502, detail="Model returned invalid JSON format.")

    ui_answer = parsed.get("recommendation", "No instructions available.")
    ui_resources = parsed.get("citations", [])

    return AskResponse(
        answer=ui_answer,
        resources=ui_resources,
        metrics=get_system_metrics()
    )
@app.get("/test-mic", response_class=HTMLResponse)
def test_mic_interface():
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>PulseRAG Voice Test</title>
        <style>
            body { font-family: sans-serif; text-align: center; margin-top: 50px; background-color: #f9f9f9; }
            button { padding: 15px 30px; font-size: 20px; cursor: pointer; border-radius: 8px; border: none; font-weight: bold; }
            #recordBtn { background-color: #ff4d4d; color: white; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
            #status { margin-top: 20px; font-weight: bold; color: #555; }
            #result { margin-top: 20px; white-space: pre-wrap; text-align: left; max-width: 600px; margin: 20px auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        </style>
    </head>
    <body>
        <h2>🚑 PulseRAG Offline Voice Assistant</h2>
        <button id="recordBtn">🎤 Start Recording</button>
        <p id="status">Ready</p>
        <div id="result"></div>

        <script>
            let mediaRecorder;
            let audioChunks = [];
            const recordBtn = document.getElementById('recordBtn');
            const statusText = document.getElementById('status');
            const resultDiv = document.getElementById('result');
            let isRecording = false;

            recordBtn.onclick = async () => {
                // Stop any current speech if the user clicks record again
                window.speechSynthesis.cancel();

                if (!isRecording) {
                    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                    mediaRecorder = new MediaRecorder(stream);
                    mediaRecorder.start();
                    isRecording = true;
                    
                    recordBtn.innerText = "⏹ Stop & Send";
                    recordBtn.style.backgroundColor = "#333";
                    statusText.innerText = "Listening...";
                    resultDiv.innerText = "";
                    
                    mediaRecorder.ondataavailable = e => {
                        audioChunks.push(e.data);
                    };
                    
                    mediaRecorder.onstop = async () => {
                        statusText.innerText = "🧠 Transcribing offline with Whisper & analyzing IFRC docs...";
                        
                        const audioBlob = new Blob(audioChunks, { type: 'audio/wav' });
                        audioChunks = [];
                        
                        const formData = new FormData();
                        formData.append("file", audioBlob, "voice_note.wav");
                        formData.append("target", "other");
                        formData.append("expertise", "normal");

                        try {
                            const response = await fetch('/ask-audio', { method: 'POST', body: formData });
                            const data = await response.json();
                            
                            statusText.innerText = "✅ Done!";
                            resultDiv.innerHTML = `<strong>Medical Recommendation:</strong><br><br>${data.answer}<br><br><strong>Sources:</strong><br>${data.resources.join(', ')}`;
                            
                            // --- NEW TEXT-TO-SPEECH LOGIC ---
                            // We tell the browser to speak the plain text answer
                            const utterance = new SpeechSynthesisUtterance(data.answer);
                            utterance.rate = 1.0; // Normal speaking speed
                            utterance.pitch = 1.0; // Normal pitch
                            window.speechSynthesis.speak(utterance);
                            // --------------------------------

                        } catch (err) {
                            statusText.innerText = "❌ Error processing request.";
                            console.error(err);
                        }
                    };
                } else {
                    mediaRecorder.stop();
                    isRecording = false;
                    recordBtn.innerText = "🎤 Start Recording";
                    recordBtn.style.backgroundColor = "#ff4d4d";
                }
            };
        </script>
    </body>
    </html>
    """
    return html_content    