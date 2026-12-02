import re
from typing import Optional, Dict
from ..config import get_setting, GEMINI_MODEL, GEMINI_FALLBACK_MODEL
from .ingestion import get_genai_client, get_bm25_index
from .retrieval import hybrid_search
from .generation import generate_response
from ..ml.fault_diagnosis import diagnoser

SUBSTATION_SINGLE_WORDS = {
    "substation", "substations", "transformer", "transformers", "breaker", "breakers", "circuit",
    "switchgear", "busbar", "busbars", "isolator", "isolators", "disconnector", "disconnectors",
    "disconnect", "relay", "relays", "interrupter", "interrupters", "fuse", "fuses", "insulator",
    "insulators", "arrester", "arresters", "surge", "reactor", "reactors", "capacitor", "capacitors",
    "switch", "switches", "cable", "cables", "bushing", "bushings", "winding", "windings", "core",
    "tank", "oltc", "buchholz", "conservator", "breather", "radiator", "ct", "pt", "cvt", "vacuum",
    "sf6", "oil", "voltage", "current", "volt", "volts", "amp", "amps", "amperage", "frequency",
    "hertz", "hz", "power", "watt", "watts", "kw", "mw", "kva", "mva", "var", "kvar", "mvar",
    "phase", "neutral", "impedance", "resistance", "reactance", "capacitance", "inductance",
    "overcurrent", "overvoltage", "undervoltage", "fault", "faults", "grounding", "ground",
    "grounded", "earth", "earthing", "earthed", "arc", "arcing", "flashover", "corona", "leakage",
    "insulation", "dielectric", "maintenance", "testing", "test", "inspection", "inspect", "sop",
    "sops", "procedure", "procedures", "checklist", "checklists", "overhaul", "servicing", "bdv",
    "dga", "moisture", "megger", "thermography", "infrared", "temperature", "pressure", "contacts",
    "mechanism", "interlock", "interlocks", "lubrication", "trip", "tripping", "clearance",
    "clearances", "creepage", "shutdown", "energize", "energized", "lockout", "tagout", "loto",
    "safety", "ppe", "danger", "hazard", "osha", "cea", "regulation", "regulations", "siemens",
    "abb", "ge", "schneider", "alstom", "electrician", "tx-200", "3ah3",
}

SUBSTATION_PHRASES = {
    "tap changer", "silica gel", "instrument transformer", "three-phase", "three phase",
    "single-phase", "single phase", "short circuit", "breakdown voltage", "dissolved gas",
    "tan delta", "power factor", "insulation resistance", "hi-pot", "de-energize", "de-energized",
    "protective equipment",
}


def is_substation_domain(query: str) -> bool:
    clean = re.sub(r"[^a-zA-Z0-9\-\s]", " ", query.lower())
    words = set(clean.split())

    # 1. Exact token match for single keywords and phrase match for multi-word terms
    if words.intersection(SUBSTATION_SINGLE_WORDS):
        return True
    if any(phrase in clean for phrase in SUBSTATION_PHRASES):
        return True

    # 2. Check BM25 score match if available
    try:
        bm25_idx = get_bm25_index()
        bm25_idx.sync_from_qdrant()
        if bm25_idx and bm25_idx.bm25:
            stop_words = {
                "what", "is", "the", "who", "how", "to", "a", "an", "of", "in", "on", "for",
                "with", "do", "does", "can", "you", "tell", "me", "explain", "are", "i",
                "should", "take", "before", "why", "give", "about",
            }
            meaningful_tokens = [w for w in words if w not in stop_words and len(w) > 2]
            if meaningful_tokens:
                scores = bm25_idx.bm25.get_scores(meaningful_tokens)
                if len(scores) > 0 and max(scores) >= 5.0:
                    return True
    except Exception:
        pass

    return False


def classify_intent(query: str) -> str:
    if diagnoser.extract_features(query) is not None:
        return "fault-diagnosis"

    clean_q = query.strip().lower()
    common_greetings = {
        "hi", "hello", "hey", "hy", "good morning", "good evening",
        "good afternoon", "who are you", "what can you do", "help",
        "thanks", "thank you", "bye", "goodbye", "cool", "ok", "okay", "great", "nice",
    }
    if clean_q in common_greetings or any(clean_q.startswith(g + " ") for g in ["hi", "hello", "hey", "hy"]):
        return "chit-chat"

    if is_substation_domain(query):
        return "technical"

    return "general"


def handle_chat(query: str, uploaded_filepath: Optional[str] = None, filename: Optional[str] = None) -> Dict:
    # 1. If a file was attached in this message, retrieve via hybrid search (already indexed)
    # and prioritize chunks from the attached filename if available.
    if uploaded_filepath:
        contexts = hybrid_search(query, top_k=5)
        if filename:
            matching = [c for c in contexts if c.get("filename") == filename]
            if not matching:
                # Pull top chunks directly from BM25 for this newly uploaded file so it's always represented
                bm25_idx = get_bm25_index()
                file_metas = [m for m in bm25_idx.metadata if m.get("filename") == filename][:3]
                contexts = file_metas + contexts
        return generate_response(query, contexts[:6])

    # 2. Check for Fault Diagnosis (Numeric readings: Ia, Ib, Ic, Va, Vb, Vc)
    features = diagnoser.extract_features(query)
    if features is not None:
        diagnosis = diagnoser.diagnose(query)
        if diagnosis and "No fault" not in diagnosis and "not available" not in diagnosis:
            contexts = hybrid_search(diagnosis, top_k=5)
            if contexts:
                rag_resp = generate_response(
                    f"Explain the following diagnosis and safety steps: {diagnosis}",
                    contexts,
                )
                rag_resp["answer"] = f"**Diagnosis Result:**\n{diagnosis}\n\n**Details & Safety:**\n{rag_resp['answer']}"
                return rag_resp
            return {"answer": diagnosis, "sources": []}
        elif diagnosis:
            return {"answer": diagnosis, "sources": []}

    # 3. Classify intent
    intent = classify_intent(query)

    # 4. Handle casual chit-chat / greetings
    if intent == "chit-chat":
        client = get_genai_client()
        if client is not None:
            primary_model = get_setting("GEMINI_MODEL", GEMINI_MODEL) or GEMINI_MODEL
            fallback_model = get_setting("GEMINI_FALLBACK_MODEL", GEMINI_FALLBACK_MODEL) or GEMINI_FALLBACK_MODEL
            prompt = (
                "You are SubBot, a friendly and expert substation electrician chatbot. "
                "Respond to this greeting or casual message directly, warmly, and concisely. "
                f"Message: {query}"
            )
            try:
                resp = client.models.generate_content(model=primary_model, contents=prompt)
                answer_text = resp.text.strip() if (resp and resp.text) else ""
                if answer_text:
                    return {"answer": answer_text, "sources": []}
            except Exception:
                try:
                    resp = client.models.generate_content(model=fallback_model, contents=prompt)
                    answer_text = resp.text.strip() if (resp and resp.text) else ""
                    if answer_text:
                        return {"answer": answer_text, "sources": []}
                except Exception as e:
                    print(f"Chit-chat fallback: {e}")
        return {
            "answer": "Hello! I am SubBot, your substation maintenance assistant. How can I help you with equipment manuals, safety SOPs, checklists, or fault diagnosis today?",
            "sources": [],
        }

    # 5. Domain check
    if not is_substation_domain(query):
        return {
            "answer": "I'm SubBot, specialized in electrical substation maintenance topics. I can help with fault diagnosis, safety SOPs, maintenance checklists, and equipment manuals.",
            "sources": [],
        }

    # 6. Technical / substation domain question -> Hybrid Retrieval + Gemini generation
    contexts = hybrid_search(query, top_k=5)
    return generate_response(query, contexts)
