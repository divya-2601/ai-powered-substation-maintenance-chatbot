from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session
from typing import List, Optional
import os
import shutil
import re

from .. import models, schemas, database
from ..auth.auth import get_current_user
from ..rag.ingestion import ingest_document
from ..rag.router import handle_chat

router = APIRouter(tags=["api"])

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.post("/chat", response_model=schemas.MessageResponse)
def post_chat(
    content: str = Form(...),
    session_id: Optional[int] = Form(None),
    file: Optional[UploadFile] = File(None),
    db: Session = Depends(database.get_db),
    current_user: models.User = Depends(get_current_user)
):
    # Setup session
    if not session_id:
        new_session = models.ChatSession(user_id=current_user.id, title=content[:20] + "...")
        db.add(new_session)
        db.commit()
        db.refresh(new_session)
        session_id = new_session.id
    else:
        # Verify session
        session = db.query(models.ChatSession).filter(models.ChatSession.id == session_id, models.ChatSession.user_id == current_user.id).first()
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

    # Save user message
    user_msg = models.Message(session_id=session_id, role="user", content=content)
    db.add(user_msg)
    db.commit()

    # Process file if any
    filepath = None
    if file:
        filepath = os.path.join(UPLOAD_DIR, f"{session_id}_{file.filename}")
        with open(filepath, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Permanently index the uploaded file into Qdrant & BM25 for all future chats
        try:
            ingest_document(filepath, file.filename)
            # Record in documents table
            existing_doc = db.query(models.Document).filter(
                models.Document.filename == file.filename,
                models.Document.user_id == current_user.id
            ).first()
            if not existing_doc:
                db_doc = models.Document(
                    user_id=current_user.id,
                    filename=file.filename,
                    file_type=file.filename.split('.')[-1],
                    indexed=True
                )
                db.add(db_doc)
                db.commit()
        except Exception as e:
            print(f"Error indexing chat-attached document: {e}")
            
    # Get answer
    result = handle_chat(content, uploaded_filepath=filepath, filename=file.filename if file else None)
    
    # Save assistant message
    answer_text = result.get("answer", "Error generating response.")
    sources = result.get("sources", [])
    
    # Simple serialization of sources into content for now, or just save answer.
    # Since DB only has 'content', we'll just append sources to content for DB storage.
    full_content = answer_text
    if sources:
        full_content += "\n\nSources:\n" + "\n".join([f"- {s['file']} (Page {s['page']})" for s in sources])
        
    asst_msg = models.Message(session_id=session_id, role="assistant", content=full_content)
    db.add(asst_msg)
    db.commit()
    db.refresh(asst_msg)

    # Return response
    return schemas.MessageResponse(
        id=asst_msg.id,
        role="assistant",
        content=answer_text,
        sources=[schemas.Source(**s) for s in sources],
        created_at=asst_msg.created_at,
        session_id=session_id
    )

@router.post("/documents", response_model=schemas.DocumentResponse)
def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(database.get_db),
    current_user: models.User = Depends(get_current_user)
):
    filepath = os.path.join(UPLOAD_DIR, f"doc_{current_user.id}_{file.filename}")
    with open(filepath, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # DB entry
    db_doc = models.Document(
        user_id=current_user.id,
        filename=file.filename,
        file_type=file.filename.split('.')[-1]
    )
    db.add(db_doc)
    db.commit()
    db.refresh(db_doc)
    
    # Trigger ingestion
    success = ingest_document(filepath, file.filename)
    if success:
        db_doc.indexed = True
        db.commit()
        db.refresh(db_doc)
    else:
        raise HTTPException(status_code=500, detail="Document ingestion failed.")
        
    return db_doc

@router.get("/documents", response_model=List[schemas.DocumentResponse])
def get_documents(db: Session = Depends(database.get_db), current_user: models.User = Depends(get_current_user)):
    return db.query(models.Document).filter(models.Document.user_id == current_user.id).all()

@router.delete("/documents/{doc_id}")
def delete_document(doc_id: int, db: Session = Depends(database.get_db), current_user: models.User = Depends(get_current_user)):
    doc = db.query(models.Document).filter(models.Document.id == doc_id, models.Document.user_id == current_user.id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
        
    # We do not delete from Qdrant/BM25 for simplicity, just DB.
    db.delete(doc)
    db.commit()
    return {"status": "ok"}

@router.get("/history", response_model=List[schemas.ChatSessionResponse])
def get_history(db: Session = Depends(database.get_db), current_user: models.User = Depends(get_current_user)):
    sessions = db.query(models.ChatSession).filter(models.ChatSession.user_id == current_user.id).order_by(models.ChatSession.created_at.desc()).all()
    return sessions

@router.get("/chats", response_model=List[schemas.ChatSessionResponse])
def get_chats(db: Session = Depends(database.get_db), current_user: models.User = Depends(get_current_user)):
    return get_history(db, current_user)

@router.get("/chats/{session_id}", response_model=schemas.ChatSessionResponse)
def get_chat_session(session_id: int, db: Session = Depends(database.get_db), current_user: models.User = Depends(get_current_user)):
    session = db.query(models.ChatSession).filter(models.ChatSession.id == session_id, models.ChatSession.user_id == current_user.id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    # We need to manually construct MessageResponses because our DB content includes appended sources.
    # For a perfect implementation, sources would be a JSON column, but this suffices for the requirement.
    messages_out = []
    for msg in session.messages:
        # Simplistic parsing out of sources just to satisfy schema
        content = msg.content
        sources = []
        if "Sources:" in content:
            parts = content.split("Sources:")
            content = parts[0].strip()
            # Try to parse lines
            # - filename.pdf (Page 1)
            for line in parts[1].strip().split('\n'):
                if line.startswith("- "):
                    # very naive
                    match = re.search(r"- (.*?) \(Page (.*?)\)", line)
                    if match:
                        sources.append({"file": match.group(1), "page": match.group(2)})
        
        messages_out.append(schemas.MessageResponse(
            id=msg.id,
            role=msg.role,
            content=content,
            sources=sources if sources else [],
            created_at=msg.created_at,
            session_id=msg.session_id
        ))
        
    # Create the session response directly to avoid validation errors
    return schemas.ChatSessionResponse(
        id=session.id,
        title=session.title,
        created_at=session.created_at,
        messages=messages_out
    )

@router.delete("/chats/{session_id}")
def delete_chat_session(
    session_id: int, 
    db: Session = Depends(database.get_db), 
    current_user: models.User = Depends(get_current_user)
):
    session = db.query(models.ChatSession).filter(
        models.ChatSession.id == session_id, 
        models.ChatSession.user_id == current_user.id
    ).first()
    if not session:
        raise HTTPException(status_code=404, detail="Chat session not found")
    
    # Permanently delete all associated messages
    db.query(models.Message).filter(models.Message.session_id == session.id).delete(synchronize_session=False)
    # Permanently delete the chat session
    db.delete(session)
    db.commit()
    return {"status": "ok", "message": f"Chat session {session_id} permanently deleted"}

