import json
import re
from .ingestion import genai_client, GEMINI_MODEL, extract_text_from_pdf, ocr_with_gemini
from .retrieval import hybrid_search
from .generation import generate_response
from ..ml.fault_diagnosis import diagnoser

SUBSTATION_KEYWORDS = {
    # Substation Equipment & Components
    "substation", "substations", "transformer", "transformers", "breaker", "breakers", "circuit", "switchgear",
    "busbar", "busbars", "isolator", "isolators", "disconnector", "disconnectors", "disconnect",
    "relay", "relays", "interrupter", "interrupters", "fuse", "fuses", "insulator", "insulators",
    "arrester", "arresters", "surge", "reactor", "reactors", "capacitor", "capacitors", "switch",
    "switches", "cable", "cables", "bushing", "bushings", "winding", "windings", "core", "tank",
    "tap changer", "oltc", "buchholz", "conservator", "breather", "silica gel", "radiator",
    "instrument transformer", "ct", "pt", "cvt", "vacuum", "sf6", "oil",
    
    # Electrical Principles & Quantities
    "voltage", "current", "volt", "volts", "amp", "amps", "amperage", "frequency", "hertz", "hz",
    "power", "watt", "watts", "kw", "mw", "kva", "mva", "var", "kvar", "mvar", "phase",
    "three-phase", "single-phase", "neutral", "impedance", "resistance", "reactance", "capacitance",
    "inductance", "short circuit", "overcurrent", "overvoltage", "undervoltage", "fault", "faults",
    "grounding", "ground", "grounded", "earth", "earthing", "earthed", "arc", "arcing", "flashover",
    "corona", "leakage", "insulation", "dielectric",
    
    # Maintenance, Operations & Safety
    "maintenance", "testing", "test", "inspection", "inspect", "sop", "sops", "procedure", "procedures",
    "checklist", "checklists", "overhaul", "servicing", "bdv", "breakdown voltage", "dga",
    "dissolved gas", "moisture", "tan delta", "power factor", "megger", "insulation resistance",
    "hi-pot", "thermography", "infrared", "temperature", "pressure", "contacts", "mechanism",
    "interlock", "interlocks", "lubrication", "trip", "tripping", "clearance", "clearances",
    "creepage", "shutdown", "de-energize", "de-energized", "energize", "energized", "lockout",
    "tagout", "loto", "safety", "ppe", "protective equipment", "danger", "hazard", "osha", "cea",
    "regulation", "regulations", "siemens", "abb", "ge", "schneider", "alstom", "electrician"
}

def is_substation_domain(query: str) -> bool:
    clean = re.sub(r'[^a-zA-Z0-9\s]', ' ', query.lower())
    words = set(clean.split())
    
    # 1. Direct keyword match
    if any(k in words or k in clean for k in SUBSTATION_KEYWORDS):
        return True
        
    # 2. Check BM25 score match if available
    try:
        from .ingestion import bm25_index
        if bm25_index and bm25_index.bm25:
            STOP_WORDS = {
                'what', 'is', 'the', 'who', 'how', 'to', 'a', 'an', 'of', 'in', 'on', 'for', 
                'with', 'do', 'does', 'can', 'you', 'tell', 'me', 'explain', 'are', 'i', 
                'should', 'take', 'before', 'why', 'give', 'about'
            }
            meaningful_tokens = [w for w in words if w not in STOP_WORDS and len(w) > 2]
            if meaningful_tokens:
                scores = bm25_index.bm25.get_scores(meaningful_tokens)
                if scores and max(scores) >= 5.0:
                    return True
    except Exception:
        pass
        
    return False

def classify_intent(query: str):
    # 1. First check if message contains fault readings (Ia, Ib, Ic, Va, Vb, Vc)
    if diagnoser.extract_features(query) is not None:
        return 'fault-diagnosis'

    # 2. Check for direct greetings / chit-chat
    clean_q = query.strip().lower()
    common_greetings = {
        "hi", "hello", "hey", "hy", "good morning", "good evening", 
        "good afternoon", "who are you", "what can you do", "help", 
        "thanks", "thank you", "bye", "goodbye", "cool", "ok", "okay", "great", "nice"
    }
    if clean_q in common_greetings or any(clean_q.startswith(g + " ") for g in ["hi", "hello", "hey", "hy"]):
        return 'chit-chat'

    # 3. Direct domain check: if technical keywords or BM25 match, it's technical
    if is_substation_domain(query):
        return 'technical'

    return 'general'

def handle_chat(query: str, uploaded_filepath: str = None, filename: str = None):
    # 1. If a file was uploaded in this message, extract and answer from it + KB via hybrid search
    if uploaded_filepath:
        file_text = ""
        if uploaded_filepath.lower().endswith(".pdf"):
            file_text = extract_text_from_pdf(uploaded_filepath)
        else:
            file_text = ocr_with_gemini(uploaded_filepath, "Extract all text from this image accurately.")
            if not file_text:
                file_text = "Failed to OCR file."
                
        # Run hybrid retrieval on KB
        contexts = hybrid_search(query, top_k=5)
        clean_file_text = file_text[:10000] if len(file_text) > 10000 else file_text
        contexts.insert(0, {"filename": filename or "Uploaded File", "text": clean_file_text, "page": "1"})
        
        return generate_response(query, contexts)

    # 2. Check for Fault Diagnosis (Numeric readings)
    features = diagnoser.extract_features(query)
    if features is not None:
        diagnosis = diagnoser.diagnose(query)
        if diagnosis and "No fault" not in diagnosis and "models are not available" not in diagnosis:
            contexts = hybrid_search(diagnosis, top_k=5)
            rag_resp = generate_response(f"Explain the following diagnosis and safety steps: {diagnosis}", contexts)
            rag_resp["answer"] = f"**Diagnosis Result:**\n{diagnosis}\n\n**Details & Safety:**\n{rag_resp['answer']}"
            return rag_resp
        elif diagnosis:
            return {
                "answer": diagnosis,
                "sources": []
            }

    # 3. Classify intent
    intent = classify_intent(query)
    
    # 4. Handle casual chit-chat / greetings -> Always answer directly with Gemini
    if 'chit' in intent or 'chat' in intent or intent == 'chit-chat':
        try:
            prompt = f"You are SubBot, a friendly and expert substation electrician chatbot. Respond to this greeting or casual message directly, warmly, and concisely without saying 'I don't know'. Message: {query}"
            resp = genai_client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
            answer_text = resp.text.strip() if (resp and resp.text) else "Hello! I am SubBot, your substation assistant. How can I help you today?"
            return {
                "answer": answer_text,
                "sources": []
            }
        except Exception as e:
            print(f"Chit-chat fallback: {e}")
            return {
                "answer": "Hello! I am SubBot, your substation assistant. How can I help you with equipment, safety, or fault diagnosis today?",
                "sources": []
            }

    # 5. Domain check: filter out general knowledge questions unrelated to substations/electrical maintenance
    if not is_substation_domain(query):
        # Return polite redirect message immediately without calling Gemini API (saves quota)
        return {
            "answer": "I'm SubBot, specialized in substation maintenance topics. I can help with fault diagnosis, safety procedures, and equipment maintenance questions.",
            "sources": []
        }

    # 6. Technical / substation domain question -> ALWAYS Hybrid Retrieval (BM25 + Qdrant with RRF)
    # Answers strictly from retrieved chunks with source citations
    contexts = hybrid_search(query, top_k=5)
    return generate_response(query, contexts)
