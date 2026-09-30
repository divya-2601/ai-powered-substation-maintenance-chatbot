import json
import re
from .ingestion import genai_client, GEMINI_MODEL

def generate_response(query: str, contexts: list):
    # Prepare context string
    context_str = ""
    for idx, c in enumerate(contexts):
        file = c.get("filename", "Unknown")
        text = c.get("text", "")
        # Extract page from metadata or text
        page = str(c.get("page", "")).strip() or "Unknown"
        if page == "Unknown" or not page:
            match = re.search(r"\[PAGE (\d+)\]", text)
            if match:
                page = match.group(1)
        context_str += f"--- SOURCE {idx+1} (File: {file}, Page: {page}) ---\n{text}\n\n"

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

    resp = None
    try:
        resp = genai_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[system_prompt, prompt]
        )
    except Exception as e_primary:
        print(f"Primary model {GEMINI_MODEL} failed ({e_primary}), falling back to gemini-3.5-flash-lite...")
        try:
            resp = genai_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[system_prompt, prompt]
            )
        except Exception as e_sec:
            raise e_primary

    try:
        
        raw_text = resp.text.strip() if resp.text else ""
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
                # Ensure sources list has entries if contexts were provided
                if not parsed.get("sources") and contexts:
                    parsed["sources"] = []
                    seen = set()
                    for c in contexts:
                        f = c.get("filename", "Unknown")
                        p = str(c.get("page", "1"))
                        if (f, p) not in seen:
                            seen.add((f, p))
                            parsed["sources"].append({"file": f, "page": p})
                return parsed
        except Exception:
            pass
            
        # Fallback if raw text returned
        fallback_sources = []
        seen = set()
        for c in contexts:
            f = c.get("filename", "Unknown")
            p = str(c.get("page", "1"))
            if (f, p) not in seen:
                seen.add((f, p))
                fallback_sources.append({"file": f, "page": p})
                
        return {
            "answer": raw_text,
            "sources": fallback_sources
        }
    except Exception as e:
        print(f"DEBUG GENERATION ERROR: {type(e)} {e}")
        err_msg = str(e)
        if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
            answer = "Gemini API rate limit temporarily reached (free tier quota). Please wait 30-40 seconds and try again."
        else:
            answer = f"Error generating response: {e}"
        return {
            "answer": answer,
            "sources": []
        }
