import os
import re
import time
import uuid
import pickle
import threading
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor

import pymupdf
from pypdf import PdfReader
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType,
)
from rank_bm25 import BM25Okapi

from ..config import (
    get_google_api_key,
    get_setting,
    GEMINI_MODEL,
    GEMINI_FALLBACK_MODEL,
    QDRANT_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    FINETUNED_EMBEDDER,
    BM25_INDEX_PATH,
)

_lock = threading.Lock()
_genai_client = None
_genai_client_key = None
_embedder = None
_qdrant_client = None
_qdrant_collection_ready = False
_bm25_index = None


def get_genai_client() -> Optional[genai.Client]:
    """Lazily initialize and return the Gemini API client if an API key is configured."""
    global _genai_client, _genai_client_key
    api_key = get_google_api_key()
    if not api_key:
        return None
    with _lock:
        if _genai_client is None or _genai_client_key != api_key:
            _genai_client = genai.Client(api_key=api_key)
            _genai_client_key = api_key
    return _genai_client


def get_embedder() -> SentenceTransformer:
    """Lazily load and cache the SentenceTransformer embedder."""
    global _embedder
    if _embedder is not None:
        return _embedder
    with _lock:
        if _embedder is None:
            if FINETUNED_EMBEDDER and os.path.exists(FINETUNED_EMBEDDER):
                try:
                    _embedder = SentenceTransformer(FINETUNED_EMBEDDER)
                    print(f"Loaded fine-tuned embedder from {FINETUNED_EMBEDDER}")
                    return _embedder
                except Exception as e:
                    print(f"Failed to load fine-tuned embedder: {e}. Falling back to {EMBEDDING_MODEL}.")
            _embedder = SentenceTransformer(EMBEDDING_MODEL)
            print(f"Loaded base embedder: {EMBEDDING_MODEL}")
    return _embedder


def get_qdrant_client() -> QdrantClient:
    """
    Lazily initialize QdrantClient.
    Uses Qdrant Cloud (QDRANT_URL + QDRANT_API_KEY) when configured,
    otherwise falls back to local persistent storage (QDRANT_PATH).
    """
    global _qdrant_client, _qdrant_collection_ready
    if _qdrant_client is not None and _qdrant_collection_ready:
        return _qdrant_client

    with _lock:
        if _qdrant_client is None:
            qdrant_url = get_setting("QDRANT_URL")
            qdrant_api_key = get_setting("QDRANT_API_KEY")
            if qdrant_url:
                _qdrant_client = QdrantClient(
                    url=qdrant_url,
                    api_key=qdrant_api_key or None,
                    timeout=30,
                )
            else:
                os.makedirs(QDRANT_PATH, exist_ok=True)
                _qdrant_client = QdrantClient(path=QDRANT_PATH)

        if not _qdrant_collection_ready:
            ensure_collection_ready(_qdrant_client)
            _qdrant_collection_ready = True

    return _qdrant_client


def ensure_collection_ready(client: QdrantClient) -> int:
    """Ensure Qdrant collection exists with the right vector dimension and payload index."""
    embedder = get_embedder()
    vector_size = embedder.get_sentence_embedding_dimension()

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
    else:
        info = client.get_collection(COLLECTION_NAME)
        vectors_cfg = info.config.params.vectors
        existing_size = getattr(vectors_cfg, "size", None)
        if existing_size is not None and existing_size != vector_size:
            raise RuntimeError(
                f"Qdrant collection '{COLLECTION_NAME}' has vector dimension {existing_size}, "
                f"but embedding model '{EMBEDDING_MODEL}' produces {vector_size} dimensions."
            )

    # Required on Qdrant Cloud for filtering/deleting by 'filename'
    if get_setting("QDRANT_URL"):
        try:
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name="filename",
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass

    return vector_size


STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "him",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "me", "more", "most",
    "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "out", "over", "own", "same", "she", "should", "so", "some", "such", "than",
    "that", "the", "their", "theirs", "them", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "with", "would", "you", "your",
}


def bm25_tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", text.lower())
    return [w for w in words if w not in STOPWORDS]


class BM25Index:
    def __init__(self, index_path: str = BM25_INDEX_PATH):
        self.index_path = index_path
        self.corpus: List[str] = []
        self.metadata: List[Dict] = []
        self.bm25: Optional[BM25Okapi] = None
        self._synced_with_qdrant = False
        self.load()

    def load(self):
        if os.path.exists(self.index_path):
            try:
                with open(self.index_path, "rb") as f:
                    data = pickle.load(f)
                self.corpus = data.get("corpus", [])
                self.metadata = data.get("metadata", [])
                if self.corpus:
                    self.bm25 = BM25Okapi([bm25_tokenize(doc) for doc in self.corpus])
            except Exception as e:
                print(f"Failed to load BM25 index from {self.index_path}: {e}")
                self.corpus = []
                self.metadata = []
                self.bm25 = None

    def save(self):
        parent = os.path.dirname(self.index_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump({"corpus": self.corpus, "metadata": self.metadata}, f)

    def rebuild(self, docs: List[str], metadatas: List[Dict]):
        self.corpus = list(docs)
        self.metadata = list(metadatas)
        if self.corpus:
            self.bm25 = BM25Okapi([bm25_tokenize(doc) for doc in self.corpus])
        else:
            self.bm25 = None
        self.save()

    def add_documents(self, docs: List[str], metadatas: List[Dict]):
        self.corpus.extend(docs)
        self.metadata.extend(metadatas)
        if self.corpus:
            self.bm25 = BM25Okapi([bm25_tokenize(doc) for doc in self.corpus])
        self.save()

    def remove_document(self, filename: str):
        """Remove all chunks belonging to a filename before re-indexing or deleting."""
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

    def sync_from_qdrant(self, force: bool = False):
        """
        Hydrate BM25 from Qdrant payloads when local disk cache is missing or out of sync.
        Ensures BM25 keyword retrieval stays persistent across Streamlit Cloud restarts.
        """
        if self._synced_with_qdrant and not force:
            return
        try:
            client = get_qdrant_client()
            point_count = client.count(collection_name=COLLECTION_NAME, exact=True).count
            if not force and point_count == len(self.corpus) and (point_count == 0 or self.bm25 is not None):
                self._synced_with_qdrant = True
                return

            docs: List[str] = []
            metas: List[Dict] = []
            offset = None
            while True:
                records, next_offset = client.scroll(
                    collection_name=COLLECTION_NAME,
                    limit=500,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for rec in records:
                    payload = rec.payload or {}
                    text = payload.get("text", "")
                    if text:
                        docs.append(text)
                        metas.append(
                            {
                                "filename": payload.get("filename", "Unknown"),
                                "text": text,
                                "page": str(payload.get("page", "1")),
                            }
                        )
                if next_offset is None:
                    break
                offset = next_offset

            self.rebuild(docs, metas)
            self._synced_with_qdrant = True
        except Exception as e:
            print(f"BM25 sync from Qdrant skipped/failed: {e}")


def get_bm25_index() -> BM25Index:
    global _bm25_index
    with _lock:
        if _bm25_index is None:
            _bm25_index = BM25Index()
    return _bm25_index


def decode_glyph_names(text: str) -> str:
    """Decodes custom CID font glyph names like /g55/g85... into clean English text."""
    if "/g" in text:
        return re.sub(
            r"/g(\d+)",
            lambda m: chr(int(m.group(1)) + 29) if int(m.group(1)) + 29 < 256 else m.group(0),
            text,
        )
    return text


def _call_gemini_ocr(image_bytes: bytes, mime_type: str, prompt: str) -> str:
    client = get_genai_client()
    if client is None:
        raise RuntimeError("GOOGLE_API_KEY / GEMINI_API_KEY is not configured for OCR.")

    primary_model = get_setting("GEMINI_MODEL", GEMINI_MODEL) or GEMINI_MODEL
    fallback_model = get_setting("GEMINI_FALLBACK_MODEL", GEMINI_FALLBACK_MODEL) or GEMINI_FALLBACK_MODEL

    try:
        resp = client.models.generate_content(
            model=primary_model,
            contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime_type), prompt],
        )
        return resp.text.strip() if resp and resp.text else ""
    except Exception as e_primary:
        print(f"Primary OCR model {primary_model} failed ({e_primary}), falling back to {fallback_model}...")
        resp = client.models.generate_content(
            model=fallback_model,
            contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime_type), prompt],
        )
        return resp.text.strip() if resp and resp.text else ""


def ocr_page_image(image_bytes: bytes, page_num: int) -> str:
    """Fast single-pass OCR focusing strictly on visible text & labels."""
    prompt = (
        "Extract only the visible text, labels, equipment designations, and numerical values "
        "from this image or diagram verbatim. Do not explain, describe, or interpret."
    )
    try:
        return _call_gemini_ocr(image_bytes, "image/png", prompt)
    except Exception as e:
        print(f"OCR failed for page {page_num}: {e}")
        return ""


def ocr_with_gemini(filepath: str, prompt: Optional[str] = None) -> str:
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
        return _call_gemini_ocr(data, mime, prompt)
    except Exception as e:
        print(f"Gemini image OCR failed: {e}")
        return ""


def extract_text_from_pdf(filepath: str, filename: str = "document.pdf") -> str:
    """
    - Fast local extraction via PyMuPDF/PyPDF for normal text pages.
    - Only sends scanned/diagram pages (<50 alphanumeric chars) to Gemini Vision OCR.
    - Parallel thread pool for concurrent OCR calls on scanned pages.
    """
    t_start = time.time()
    print(f"[{filename}] Opening PDF for extraction...")

    with pymupdf.open(filepath) as doc:
        total_pages = len(doc)
        print(f"[{filename}] Total pages: {total_pages}")

        pypdf_reader = None
        page_results = ["" for _ in range(total_pages)]
        scanned_pages: List[Tuple[int, bytes]] = []

        for i in range(total_pages):
            text = ""
            t_fitz = doc[i].get_text() or ""
            if sum(1 for c in t_fitz if c.isalnum()) >= 50:
                text = t_fitz.strip()
            else:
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
                page = doc[i]
                if len(page.get_images()) > 0 or len(page.get_drawings()) > 0:
                    pix = page.get_pixmap(dpi=150)
                    scanned_pages.append((i, pix.tobytes("png")))
                elif text.strip():
                    page_results[i] = text.strip()

            if (i + 1) % 10 == 0 or (i + 1) == total_pages:
                print(f"[{filename}] Checked page {i + 1}/{total_pages}...")

    if scanned_pages:
        if get_genai_client() is None:
            print(f"[{filename}] Skipping OCR on {len(scanned_pages)} scanned page(s): API key not configured.")
        else:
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
                        print(f"[{filename}] OCR worker error on page {idx + 1}: {e}")

    assembled_text = ""
    for i, pt in enumerate(page_results):
        if pt.strip():
            assembled_text += f"\n[PAGE {i + 1}]\n" + pt.strip() + "\n"

    t_elapsed = time.time() - t_start
    print(f"[{filename}] Text extraction finished in {t_elapsed:.2f}s ({len(assembled_text)} chars across {total_pages} pages)")
    return assembled_text


def extract_text_from_file(filepath: str, filename: str) -> str:
    """Extract text from PDF, TXT, or image files."""
    lower = filepath.lower()
    if lower.endswith(".pdf"):
        return extract_text_from_pdf(filepath, filename)
    if lower.endswith(".txt"):
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read().strip()
        return f"\n[PAGE 1]\n{content}\n" if content else ""
    return ocr_with_gemini(filepath)


def chunk_document_text(text: str, chunk_size: int = 750, chunk_overlap: int = 180) -> List[str]:
    """Split extracted document text into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)


def ingest_document(filepath: str, filename: str) -> bool:
    """
    Full ingestion pipeline:
    1. Text extraction (PyMuPDF / PyPDF + selective parallel Gemini OCR).
    2. Recursive chunking with page number tracking.
    3. Batched SentenceTransformer embeddings (normalized).
    4. Batched Qdrant upsert.
    5. BM25 index update & persistence.
    """
    t_start = time.time()
    print(f"[{filename}] Starting document ingestion...")

    text = extract_text_from_file(filepath, filename)
    if not text or not text.strip():
        print(f"[{filename}] Ingestion failed: No text extracted.")
        return False

    chunks = chunk_document_text(text, chunk_size=750, chunk_overlap=180)
    if not chunks:
        return False

    embedder = get_embedder()
    qdrant = get_qdrant_client()
    bm25_idx = get_bm25_index()
    bm25_idx.sync_from_qdrant()

    embeddings = embedder.encode(
        chunks,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    # Remove existing chunks for this filename before re-indexing
    delete_document_from_store(filename)

    points: List[PointStruct] = []
    metadatas: List[Dict] = []
    current_page = "1"
    for i, chunk in enumerate(chunks):
        chunk_id = str(uuid.uuid4())
        matches = re.findall(r"\[PAGE (\d+)\]", chunk)
        if matches:
            current_page = matches[-1]
        meta = {"filename": filename, "text": chunk, "page": current_page}
        points.append(PointStruct(id=chunk_id, vector=embeddings[i].tolist(), payload=meta))
        metadatas.append(meta)

    batch_size = 200
    for start_idx in range(0, len(points), batch_size):
        batch = points[start_idx : start_idx + batch_size]
        is_last = start_idx + batch_size >= len(points)
        qdrant.upsert(collection_name=COLLECTION_NAME, points=batch, wait=is_last)

    bm25_idx.add_documents(chunks, metadatas)
    bm25_idx._synced_with_qdrant = True

    t_total = time.time() - t_start
    print(f"[{filename}] Ingestion completed in {t_total:.2f}s ({len(chunks)} chunks indexed)")
    return True


def delete_document_from_store(filename: str) -> None:
    """Remove all chunks for a given filename from both Qdrant and BM25."""
    bm25_idx = get_bm25_index()
    bm25_idx.remove_document(filename)
    try:
        qdrant = get_qdrant_client()
        qdrant.delete(
            collection_name=COLLECTION_NAME,
            points_selector=Filter(
                must=[FieldCondition(key="filename", match=MatchValue(value=filename))]
            ),
        )
    except Exception as e:
        print(f"Error deleting '{filename}' from Qdrant: {e}")


def list_indexed_documents() -> List[Dict]:
    """Return unique indexed document filenames and chunk counts from Qdrant."""
    qdrant = get_qdrant_client()
    counts: Dict[str, int] = {}
    offset = None
    while True:
        records, next_offset = qdrant.scroll(
            collection_name=COLLECTION_NAME,
            limit=500,
            offset=offset,
            with_payload=["filename"],
            with_vectors=False,
        )
        for rec in records:
            fname = (rec.payload or {}).get("filename")
            if fname:
                counts[fname] = counts.get(fname, 0) + 1
        if next_offset is None:
            break
        offset = next_offset

    return [{"filename": k, "chunks": v} for k, v in sorted(counts.items())]
