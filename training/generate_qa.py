import os
import io
import json
import time
import hashlib
from dotenv import load_dotenv
from pypdf import PdfReader, PdfWriter
from google import genai
from google.genai.errors import APIError
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# We check for a new GEMINI_MODEL name, default to what's in env or a known current one
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

# Initialize genai client
# Make sure GOOGLE_API_KEY or GEMINI_API_KEY is available in .env
client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"))

RAW_DOCS_DIR = "data/raw_docs"
QA_PAIRS_FILE = "data/qa_pairs/pairs.jsonl"

def get_chunk_hash(chunk_text):
    return hashlib.md5(chunk_text.encode('utf-8')).hexdigest()

def process_pdfs():
    os.makedirs(os.path.dirname(QA_PAIRS_FILE), exist_ok=True)
    
    # Load already processed chunks to support resume
    processed_hashes = set()
    if os.path.exists(QA_PAIRS_FILE):
        with open(QA_PAIRS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                try:
                    data = json.loads(line)
                    processed_hashes.add(get_chunk_hash(data.get("positive_chunk", "")))
                except json.JSONDecodeError:
                    pass

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2500, # ~500 tokens
        chunk_overlap=400, # ~80 tokens
        separators=["\n\n", "\n", " ", ""]
    )
    
    for filename in os.listdir(RAW_DOCS_DIR):
        if not filename.lower().endswith(".pdf"):
            continue
            
        filepath = os.path.join(RAW_DOCS_DIR, filename)
        print(f"Processing {filename}...")
        
        try:
            reader = PdfReader(filepath)
        except Exception as e:
            print(f"Failed to read {filename}: {e}")
            continue
            
        accumulated_text = ""
        current_page_num = 1
        
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                text = text.strip()
            
            # If text is too short, assume it's a scanned page and use Gemini Vision
            if not text or len(text) < 50:
                print(f"  Page {i+1} appears to be scanned. Using Gemini Vision...")
                writer = PdfWriter()
                writer.add_page(page)
                
                temp_pdf_path = f"temp_page_{i}.pdf"
                with open(temp_pdf_path, "wb") as f:
                    writer.write(f)
                
                try:
                    # Upload file to Gemini
                    uploaded_file = client.files.upload(file=temp_pdf_path)
                    # Request text extraction
                    response = client.models.generate_content(
                        model=MODEL_NAME,
                        contents=[uploaded_file, "Extract all the text from this document accurately. Do not add any extra commentary."]
                    )
                    if response.text:
                        text = response.text.strip()
                except Exception as e:
                    print(f"  Error extracting text with Gemini on page {i+1}: {e}")
                finally:
                    if os.path.exists(temp_pdf_path):
                        os.remove(temp_pdf_path)
            
            if text:
                # Add to chunk accumulation. We'll just chunk everything at the end of the document, 
                # but to keep track of pages we can inject a page marker
                accumulated_text += f"\n[PAGE {i+1}]\n" + text + "\n"
        
        # Chunking
        chunks = text_splitter.split_text(accumulated_text)
        print(f"  Split into {len(chunks)} chunks. Generating QA pairs...")
        
        with open(QA_PAIRS_FILE, "a", encoding="utf-8") as out_f:
            for chunk in chunks:
                chunk_hash = get_chunk_hash(chunk)
                if chunk_hash in processed_hashes:
                    continue
                
                # Extract page number for metadata
                page_match = [word for word in chunk.split() if word.startswith("[PAGE")]
                page_num = page_match[0] if page_match else "unknown"
                
                prompt = f"""
You are an expert electrician training a chatbot.
Based on the text below, generate 3 realistic, specific questions that an electrician might ask, which can be answered by this text. 
Focus on fault symptoms, safety steps, checklist tasks, and equipment codes if available.
Return the result strictly as a JSON array of strings. Do not include markdown formatting like ```json.

TEXT:
{chunk}
"""
                
                retries = 3
                for attempt in range(retries):
                    try:
                        response = client.models.generate_content(
                            model=MODEL_NAME,
                            contents=prompt
                        )
                        raw_json = response.text.strip()
                        if raw_json.startswith("```json"):
                            raw_json = raw_json[7:]
                        if raw_json.endswith("```"):
                            raw_json = raw_json[:-3]
                            
                        questions = json.loads(raw_json.strip())
                        
                        for q in questions:
                            pair = {
                                "question": q,
                                "positive_chunk": chunk,
                                "source": filename,
                                "page": page_num
                            }
                            out_f.write(json.dumps(pair) + "\n")
                        
                        processed_hashes.add(chunk_hash)
                        out_f.flush()
                        time.sleep(1) # Simple rate limiting
                        break # Success, break retry loop
                    except APIError as e:
                        if attempt < retries - 1:
                            wait_time = (attempt + 1) * 5
                            print(f"  Rate limit or API error: {e}. Retrying in {wait_time}s...")
                            time.sleep(wait_time)
                        else:
                            print(f"  Failed after {retries} retries: {e}")
                    except Exception as e:
                        print(f"  Error parsing response: {e}")
                        break

if __name__ == "__main__":
    process_pdfs()
