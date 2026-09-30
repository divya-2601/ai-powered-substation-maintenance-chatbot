import os
import re
import time
import uuid
import pickle
import pymupdf
from pypdf import PdfReader
from concurrent.futures import ThreadPoolExecutor
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from rank_bm25 import BM25Okapi
from ..config import (
    GEMINI_API_KEY, GEMINI_MODEL, QDRANT_PATH, 
    COLLECTION_NAME, EMBEDDING_MODEL, FINETUNED_EMBEDDER, BM25_INDEX_PATH
)

# Initialize Gemini
genai_client = genai.Client(api_key=GEMINI_API_KEY)

# Initialize Embedder
if os.path.exists(FINETUNED_EMBEDDER):
    try:
        embedder = SentenceTransformer(FINETUNED_EMBEDDER)
        print("Loaded finetuned embedder")
    except Exception as e:
        print(f"Failed to load finetuned embedder: {e}. Falling back to base.")
        embedder = SentenceTransformer(EMBEDDING_MODEL)
else:
    embedder = SentenceTransformer(EMBEDDING_MODEL)

# Initialize Qdrant
os.makedirs(QDRANT_PATH, exist_ok=True)
qdrant = QdrantClient(path=QDRANT_PATH)

vector_size = embedder.get_sentence_embedding_dimension()

if not qdrant.collection_exists(COLLECTION_NAME):
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

STOPWORDS = {
    'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are',
    'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by',
    'for', 'from', 'further', 'had', 'has', 'have', 'having', 'he', 'her', 'here', 'hers', 'him',
    'his', 'how', 'i', 'if', 'in', 'into', 'is', 'it', 'its', 'itself', 'me', 'more', 'most',
    'my', 'myself', 'no', 'nor', 'not', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'ought',
    'our', 'ours', 'out', 'over', 'own', 'same', 'she', 'should', 'so', 'some', 'such', 'than',
    'that', 'the', 'their', 'theirs', 'them', 'then', 'there', 'these', 'they', 'this', 'those',
    'through', 'to', 'too', 'under', 'until', 'up', 'very', 'was', 'we', 'were', 'what', 'when',
    'where', 'which', 'while', 'who', 'whom', 'why', 'with', 'would', 'you', 'your'
}

def bm25_tokenize(text: str):
    words = re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", text.lower())
    return [w for w in words if w not in STOPWORDS]

class BM25Index:
    def __init__(self):
        self.corpus = []
        self.metadata = []
        self.bm25 = None
        self.load()

    def load(self):
        if os.path.exists(BM25_INDEX_PATH):
            with open(BM25_INDEX_PATH, 'rb') as f:
                data = pickle.load(f)
                self.corpus = data['corpus']
                self.metadata = data['metadata']
                if self.corpus:
                    self.bm25 = BM25Okapi([bm25_tokenize(doc) for doc in self.corpus])
    
    def save(self):
        with open(BM25_INDEX_PATH, 'wb') as f:
            pickle.dump({'corpus': self.corpus, 'metadata': self.metadata}, f)

    def add_documents(self, docs, metadatas):
        self.corpus.extend(docs)
        self.metadata.extend(metadatas)
        if self.corpus:
            self.bm25 = BM25Okapi([bm25_tokenize(doc) for doc in self.corpus])
        self.save()

    def remove_document(self, filename):
        """Remove all chunks belonging to a filename before re-indexing."""
        new_corpus = []
        new_metadata = []
        for doc, meta in zip(self.corpus, self.metadata):
            if meta.get("filename") != filename:
                new_corpus.append(doc)
                new_metadata.append(meta)
        self.corpus = new_corpus
        self.metadata = new_metadata
        if self.corpus:
            self.bm25 = BM25Okapi([bm25_tokenize(doc) for doc in self.corpus])
        else:
            self.bm25 = None
        self.save()

bm25_index = BM25Index()

def decode_glyph_names(text: str) -> str:
    """Decodes custom CID font glyph names like /g55/g85... into clean English text."""
    if '/g' in text:
        return re.sub(
            r'/g(\d+)',
            lambda m: chr(int(m.group(1)) + 29) if int(m.group(1)) + 29 < 256 else m.group(0),
            text
        )
    return text

def ocr_page_image(image_bytes: bytes, page_num: int) -> str:
    """
    Requirement 6: Fast single-pass OCR focusing strictly on visible text & labels
    without deep diagram interpretation.
    """
    prompt = (
        "Extract only the visible text, labels, equipment designations, and numerical values "
        "from this image or diagram verbatim. Do not explain, describe, or interpret."
    )
    try:
        resp = genai_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                prompt
            ]
        )
        return resp.text.strip() if resp and resp.text else ""
    except Exception as e:
        try:
            resp = genai_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                    prompt
                ]
            )
            return resp.text.strip() if resp and resp.text else ""
        except Exception as e2:
            print(f"OCR failed for page {page_num}: {e2}")
            return ""

def ocr_with_gemini(filepath: str, prompt: str = None) -> str:
    """Fast single-pass OCR for standalone image files."""
    if prompt is None:
        prompt = (
            "Extract only the visible text, labels, equipment designations, and numerical values "
            "from this image or diagram verbatim. Do not explain, describe, or interpret."
        )
    try:
        with open(filepath, "rb") as f:
            data = f.read()
        mime = "image/jpeg" if filepath.lower().endswith((".jpg", ".jpeg")) else "image/png"
        resp = genai_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[types.Part.from_bytes(data=data, mime_type=mime), prompt]
        )
        return resp.text.strip() if resp and resp.text else ""
    except Exception as e:
        print(f"Primary Gemini OCR failed ({e}), falling back to gemini-3.5-flash-lite...")
        try:
            with open(filepath, "rb") as f:
                data = f.read()
            mime = "image/jpeg" if filepath.lower().endswith((".jpg", ".jpeg")) else "image/png"
            resp = genai_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[types.Part.from_bytes(data=data, mime_type=mime), prompt]
            )
            return resp.text.strip() if resp and resp.text else ""
        except Exception as e_fallback:
            print(f"Gemini OCR fallback failed: {e_fallback}")
            return ""

def extract_text_from_pdf(filepath: str, filename: str = "document.pdf") -> str:
    """
    Requirements 1, 2, 5 & 6:
    - Fast local extraction via PyMuPDF/PyPDF for normal pages.
    - Zero Gemini calls for normal text pages.
    - Only sends pages with little/no text (<50 chars) to Gemini Vision OCR.
    - Parallel thread pool for concurrent OCR calls on scanned pages.
    - Progress logs every 10 pages.
    """
    t_start = time.time()
    print(f"[{filename}] Opening PDF for fast extraction...")
    doc = pymupdf.open(filepath)
    total_pages = len(doc)
    print(f"[{filename}] Total pages: {total_pages}")

    pypdf_reader = None

    page_results = ["" for _ in range(total_pages)]
    scanned_pages = []  # List of (page_idx, pixmap_bytes)

    # Step 1: Fast local extraction (PyMuPDF / PyPDF)
    for i in range(total_pages):
        text = ""
        # 1. Try PyMuPDF first
        t_fitz = doc[i].get_text() or ""
        if sum(1 for c in t_fitz if c.isalnum()) >= 50:
            text = t_fitz.strip()
        else:
            # 2. Try PyPDF fallback if PyMuPDF had font encoding / glyph issues
            if pypdf_reader is None:
                try:
                    pypdf_reader = PdfReader(filepath)
                except Exception:
                    pass
            if pypdf_reader and i < len(pypdf_reader.pages):
                try:
                    t_pypdf = pypdf_reader.pages[i].extract_text() or ""
                    t_pypdf = decode_glyph_names(t_pypdf)
                    if sum(1 for c in t_pypdf if c.isalnum()) >= 50:
                        text = t_pypdf.strip()
                except Exception:
                    pass

        if len(text.strip()) >= 50:
            page_results[i] = text
        else:
            # Requirement 1: Only pages with little/no text (<50 chars) are flagged for Gemini Vision
            page = doc[i]
            if len(page.get_images()) > 0 or len(page.get_drawings()) > 0:
                pix = page.get_pixmap(dpi=150)
                scanned_pages.append((i, pix.tobytes("png")))
            elif text.strip():
                page_results[i] = text.strip()

        # Requirement 5: Progress log every 10 pages
        if (i + 1) % 10 == 0 or (i + 1) == total_pages:
            print(f"[{filename}] Checked page {i+1}/{total_pages}...")

    # Step 2 (Requirement 2): Parallel thread pool for OCR calls on scanned pages
    if scanned_pages:
        print(f"[{filename}] Running parallel Gemini OCR on {len(scanned_pages)} scanned/diagram page(s)...")
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                executor.submit(ocr_page_image, img_bytes, idx + 1): idx
                for idx, img_bytes in scanned_pages
            }
            for future in futures:
                idx = futures[future]
                try:
                    ocr_text = future.result()
                    if ocr_text:
                        page_results[idx] = ocr_text
                except Exception as e:
                    print(f"[{filename}] OCR worker error on page {idx+1}: {e}")

    # Step 3: Assemble into full document text with page markers
    assembled_text = ""
    for i, pt in enumerate(page_results):
        if pt.strip():
            assembled_text += f"\n[PAGE {i+1}]\n" + pt.strip() + "\n"

    t_elapsed = time.time() - t_start
    print(f"[{filename}] Text extraction finished in {t_elapsed:.2f}s ({len(assembled_text)} characters across {total_pages} pages)")
    return assembled_text

def ingest_document(filepath: str, filename: str) -> bool:
    """
    Full optimized ingestion pipeline:
    1. Fast local text extraction (PyMuPDF / PyPDF) with selective parallel Gemini OCR.
    2. Document chunking with page number tracking.
    3. Batched SentenceTransformer embedding (batch_size=64).
    4. Batched Qdrant vector upsert (batches of 200).
    5. Batched BM25 update & disk persistence.
    6. Detailed progress and timing logs.
    """
    t_start = time.time()
    print(f"\n==================================================")
    print(f"[{filename}] Starting optimized document ingestion...")
    print(f"==================================================")

    if filepath.lower().endswith('.pdf'):
        text = extract_text_from_pdf(filepath, filename)
    else:
        text = ocr_with_gemini(filepath)

    if not text or not text.strip():
        print(f"[{filename}] Ingestion failed: No text extracted.")
        return False

    # Chunking (Requirement 1: chunk overlap 180 chars to prevent cut-off context)
    t_chunk_start = time.time()
    splitter = RecursiveCharacterTextSplitter(chunk_size=750, chunk_overlap=180)
    chunks = splitter.split_text(text)
    print(f"[{filename}] Created {len(chunks)} chunks in {time.time() - t_chunk_start:.2f}s")

    if not chunks:
        return False

    # Batch Embedding (Requirement 3)
    t_embed_start = time.time()
    print(f"[{filename}] Embedding {len(chunks)} chunks in batches of 64...")
    embeddings = embedder.encode(
        chunks,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True
    )
    print(f"[{filename}] Embeddings generated in {time.time() - t_embed_start:.2f}s")

    # Clean up existing points for this document if re-indexing
    bm25_index.remove_document(filename)
    try:
        qdrant.delete(
            collection_name=COLLECTION_NAME,
            points_selector=Filter(
                must=[FieldCondition(key="filename", match=MatchValue(value=filename))]
            )
        )
    except Exception:
        pass

    # Prepare Qdrant points
    points = []
    metadatas = []
    for i, chunk in enumerate(chunks):
        chunk_id = str(uuid.uuid4())
        page = "1"
        match = re.search(r"\[PAGE (\d+)\]", chunk)
        if match:
            page = match.group(1)
        meta = {"filename": filename, "text": chunk, "page": page}
        points.append(PointStruct(id=chunk_id, vector=embeddings[i].tolist(), payload=meta))
        metadatas.append(meta)

    # Batch Qdrant Upsert (Requirement 4)
    t_upsert_start = time.time()
    print(f"[{filename}] Upserting {len(points)} points into Qdrant collection '{COLLECTION_NAME}' in batches of 200...")
    BATCH_SIZE = 200
    for start_idx in range(0, len(points), BATCH_SIZE):
        batch = points[start_idx:start_idx + BATCH_SIZE]
        is_last = (start_idx + BATCH_SIZE >= len(points))
        qdrant.upsert(collection_name=COLLECTION_NAME, points=batch, wait=is_last)
    print(f"[{filename}] Qdrant batched upsert completed in {time.time() - t_upsert_start:.2f}s")

    # BM25 Update
    t_bm25_start = time.time()
    print(f"[{filename}] Updating BM25 index...")
    bm25_index.add_documents(chunks, metadatas)
    print(f"[{filename}] BM25 updated and saved in {time.time() - t_bm25_start:.2f}s")

    # Total time taken (Requirement 5)
    t_total = time.time() - t_start
    print(f"==================================================")
    print(f"[{filename}] SUCCESS: Ingestion completed in {t_total:.2f}s! ({len(chunks)} chunks indexed)")
    print(f"==================================================\n")
    return True
