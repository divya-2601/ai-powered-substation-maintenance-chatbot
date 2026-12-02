import os
from typing import List, Dict, Optional
from sqlalchemy.orm import Session

from backend.app import models
from backend.app.config import UPLOAD_DIR, SAMPLE_DOCS_DIR
from backend.app.rag.ingestion import (
    ingest_document,
    delete_document_from_store,
    list_indexed_documents,
)


def sanitize_filename(filename: str) -> str:
    base = os.path.basename(filename or "uploaded_file").strip()
    return base or "uploaded_file"


def save_and_index_document(
    db: Session,
    user_id: int,
    filename: str,
    file_bytes: bytes,
    prefix: str = "doc",
) -> Dict:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    safe_name = sanitize_filename(filename)
    filepath = os.path.join(UPLOAD_DIR, f"{prefix}_{user_id}_{safe_name}")

    with open(filepath, "wb") as f:
        f.write(file_bytes)

    existing_doc = (
        db.query(models.Document)
        .filter(models.Document.filename == safe_name, models.Document.user_id == user_id)
        .first()
    )
    if existing_doc is None:
        db_doc = models.Document(
            user_id=user_id,
            filename=safe_name,
            file_type=safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else "unknown",
            indexed=False,
        )
        db.add(db_doc)
        db.commit()
        db.refresh(db_doc)
    else:
        db_doc = existing_doc

    success = ingest_document(filepath, safe_name)
    if success:
        db_doc.indexed = True
        db.commit()
        db.refresh(db_doc)
    else:
        raise RuntimeError(f"Could not extract text or index '{safe_name}'.")

    return {
        "id": db_doc.id,
        "filename": db_doc.filename,
        "file_type": db_doc.file_type,
        "indexed": db_doc.indexed,
        "created_at": db_doc.created_at,
        "filepath": filepath,
    }


def list_user_documents(db: Session, user_id: int) -> List[Dict]:
    """
    Combine user SQLite document records with vector store records so documents
    stored persistently in Qdrant Cloud still show up after a Streamlit restart.
    """
    db_docs = db.query(models.Document).filter(models.Document.user_id == user_id).all()
    by_name: Dict[str, Dict] = {}
    for d in db_docs:
        by_name[d.filename] = {
            "id": d.id,
            "filename": d.filename,
            "file_type": d.file_type,
            "indexed": d.indexed,
            "created_at": d.created_at,
            "chunks": None,
        }

    try:
        qdrant_docs = list_indexed_documents()
        for qd in qdrant_docs:
            fname = qd["filename"]
            if fname in by_name:
                by_name[fname]["chunks"] = qd["chunks"]
                by_name[fname]["indexed"] = True
            else:
                new_doc = models.Document(
                    user_id=user_id,
                    filename=fname,
                    file_type=fname.rsplit(".", 1)[-1].lower() if "." in fname else "pdf",
                    indexed=True,
                )
                db.add(new_doc)
                db.commit()
                db.refresh(new_doc)
                by_name[fname] = {
                    "id": new_doc.id,
                    "filename": fname,
                    "file_type": new_doc.file_type,
                    "indexed": True,
                    "created_at": new_doc.created_at,
                    "chunks": qd["chunks"],
                }
    except Exception as e:
        print(f"Could not sync document list from Qdrant: {e}")

    return list(by_name.values())


def delete_user_document(db: Session, user_id: int, doc_id: int) -> bool:
    doc = (
        db.query(models.Document)
        .filter(models.Document.id == doc_id, models.Document.user_id == user_id)
        .first()
    )
    if not doc:
        return False
    filename = doc.filename
    db.delete(doc)
    db.commit()
    delete_document_from_store(filename)
    return True


def list_available_sample_docs() -> List[str]:
    if not os.path.isdir(SAMPLE_DOCS_DIR):
        return []
    return sorted(
        f for f in os.listdir(SAMPLE_DOCS_DIR) if f.lower().endswith((".pdf", ".txt"))
    )


def ingest_sample_docs(db: Session, user_id: int, filenames: Optional[List[str]] = None) -> List[str]:
    available = list_available_sample_docs()
    targets = [f for f in available if filenames is None or f in filenames]
    indexed = []
    for fname in targets:
        fpath = os.path.join(SAMPLE_DOCS_DIR, fname)
        with open(fpath, "rb") as f:
            data = f.read()
        save_and_index_document(db, user_id, fname, data, prefix="sample")
        indexed.append(fname)
    return indexed
