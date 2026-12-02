import json
import re
from typing import List, Dict
from ..config import get_setting, GEMINI_MODEL, GEMINI_FALLBACK_MODEL
from .ingestion import get_genai_client


def _dedupe_sources(contexts: List[Dict]) -> List[Dict]:
    sources = []
    seen = set()
    for c in contexts:
        f = c.get("filename", "Unknown")
        p = str(c.get("page", "1")).strip() or "1"
        if (f, p) not in seen:
            seen.add((f, p))
            sources.append({"file": f, "page": p})
    return sources


def generate_response(query: str, contexts: List[Dict]) -> Dict:
    """Generate a grounded markdown answer with document and page references using Gemini."""
    if not contexts:
        return {
            "answer": (
                "No relevant substation maintenance documents were found in the knowledge base for your query. "
                "Please upload and index the relevant manual, SOP, or safety bulletin (or load the sample documents) and try again."
            ),
            "sources": [],
        }

    client = get_genai_client()
    if client is None:
        return {
            "answer": (
                "Gemini API key is not configured. Please set `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) "
                "in your environment or Streamlit Secrets to generate responses."
            ),
            "sources": _dedupe_sources(contexts),
        }

    context_str = ""
    for idx, c in enumerate(contexts):
        file = c.get("filename", "Unknown")
        text = c.get("text", "")
        page = str(c.get("page", "")).strip() or "Unknown"
        if page == "Unknown" or not page:
            match = re.search(r"\[PAGE (\d+)\]", text)
            if match:
                page = match.group(1)
        context_str += f"--- SOURCE {idx + 1} (File: {file}, Page: {page}) ---\n{text}\n\n"

    system_prompt = """
You are an expert substation electrician assistant.
Answer the user's question using ONLY the provided context.
- Use short, numbered steps where applicable.
- Always add safety warnings for any tasks involving live equipment.
- If the context does not contain enough information to answer the question, do NOT guess. Instead, explicitly state what information is missing.

Return your final answer STRICTLY as a JSON object with the following schema:
{
  "answer": "Your detailed markdown-formatted answer here.",
  "sources": [
    {"file": "filename.pdf", "page": "page_number"}
  ]
}
Do not include any outside formatting like ```json.
"""

    prompt = f"CONTEXT:\n{context_str}\n\nUSER QUESTION:\n{query}"

    primary_model = get_setting("GEMINI_MODEL", GEMINI_MODEL) or GEMINI_MODEL
    fallback_model = get_setting("GEMINI_FALLBACK_MODEL", GEMINI_FALLBACK_MODEL) or GEMINI_FALLBACK_MODEL

    try:
        try:
            resp = client.models.generate_content(
                model=primary_model,
                contents=[system_prompt, prompt],
            )
        except Exception as e_primary:
            print(f"Primary model {primary_model} failed ({e_primary}), falling back to {fallback_model}...")
            resp = client.models.generate_content(
                model=fallback_model,
                contents=[system_prompt, prompt],
            )

        raw_text = resp.text.strip() if resp and resp.text else ""
        clean_json = raw_text
        if clean_json.startswith("```json"):
            clean_json = clean_json[7:]
        elif clean_json.startswith("```"):
            clean_json = clean_json[3:]
        if clean_json.endswith("```"):
            clean_json = clean_json[:-3]

        try:
            parsed = json.loads(clean_json.strip())
            if isinstance(parsed, dict) and "answer" in parsed:
                if not parsed.get("sources") and contexts:
                    parsed["sources"] = _dedupe_sources(contexts)
                else:
                    # Normalize source dicts
                    norm_sources = []
                    for s in parsed.get("sources", []):
                        if isinstance(s, dict):
                            norm_sources.append(
                                {
                                    "file": str(s.get("file", "Unknown")),
                                    "page": str(s.get("page", "1")),
                                }
                            )
                    parsed["sources"] = norm_sources or _dedupe_sources(contexts)
                return parsed
        except Exception:
            pass

        return {
            "answer": raw_text or "No response returned by Gemini.",
            "sources": _dedupe_sources(contexts),
        }
    except Exception as e:
        err_msg = str(e)
        if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
            answer = "Gemini API rate limit temporarily reached. Please wait 30-40 seconds and try again."
        else:
            answer = f"Error generating response: {e}"
        return {
            "answer": answer,
            "sources": [],
        }
