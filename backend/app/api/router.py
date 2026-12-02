from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session
from typing import List, Optional

from .. import models, schemas, database
from ..auth.auth import get_current_user
from backend.services.chat_service import (
    process_chat_message,
    get_user_sessions,
    get_session_messages,
    delete_session,
)
from backend.services.document_service import (
    save_and_index_document,
    list_user_documents,
    delete_user_document,
)

router = APIRouter(tags=["api"])


@router.post("/chat", response_model=schemas.MessageResponse)
def post_chat(
    content: str = Form(...),
    session_id: Optional[int] = Form(None),
    file: Optional[UploadFile] = File(None),
    db: Session = Depends(database.get_db),
    current_user: models.User = Depends(get_current_user),
):
    attached_filename = file.filename if file else None
    attached_bytes = file.file.read() if file else None
    try:
        resp = process_chat_message(
            db=db,
            user_id=current_user.id,
            content=content,
            session_id=session_id,
            attached_filename=attached_filename,
            attached_bytes=attached_bytes,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return schemas.MessageResponse(
        id=resp["id"],
        role=resp["role"],
        content=resp["content"],
        sources=[schemas.Source(**s) for s in resp.get("sources", [])],
        created_at=resp["created_at"],
        session_id=resp["session_id"],
    )


@router.post("/documents", response_model=schemas.DocumentResponse)
def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(database.get_db),
    current_user: models.User = Depends(get_current_user),
):
    file_bytes = file.file.read()
    try:
        doc = save_and_index_document(
            db=db,
            user_id=current_user.id,
            filename=file.filename,
            file_bytes=file_bytes,
            prefix="doc",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Document ingestion failed: {e}")
    return schemas.DocumentResponse(
        id=doc["id"],
        filename=doc["filename"],
        file_type=doc["file_type"],
        indexed=doc["indexed"],
        created_at=doc["created_at"],
    )


@router.get("/documents", response_model=List[schemas.DocumentResponse])
def get_documents(
    db: Session = Depends(database.get_db),
    current_user: models.User = Depends(get_current_user),
):
    docs = list_user_documents(db, current_user.id)
    return [
        schemas.DocumentResponse(
            id=d["id"],
            filename=d["filename"],
            file_type=d["file_type"],
            indexed=d["indexed"],
            created_at=d["created_at"],
        )
        for d in docs
    ]


@router.delete("/documents/{doc_id}")
def delete_document(
    doc_id: int,
    db: Session = Depends(database.get_db),
    current_user: models.User = Depends(get_current_user),
):
    deleted = delete_user_document(db, current_user.id, doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "ok"}


@router.get("/history", response_model=List[schemas.ChatSessionResponse])
def get_history(
    db: Session = Depends(database.get_db),
    current_user: models.User = Depends(get_current_user),
):
    return get_user_sessions(db, current_user.id)


@router.get("/chats", response_model=List[schemas.ChatSessionResponse])
def get_chats(
    db: Session = Depends(database.get_db),
    current_user: models.User = Depends(get_current_user),
):
    return get_user_sessions(db, current_user.id)


@router.get("/chats/{session_id}", response_model=schemas.ChatSessionResponse)
def get_chat_session(
    session_id: int,
    db: Session = Depends(database.get_db),
    current_user: models.User = Depends(get_current_user),
):
    data = get_session_messages(db, current_user.id, session_id)
    if not data:
        raise HTTPException(status_code=404, detail="Session not found")

    messages_out = [
        schemas.MessageResponse(
            id=m["id"],
            role=m["role"],
            content=m["content"],
            sources=[schemas.Source(**s) for s in m.get("sources", [])],
            created_at=m["created_at"],
            session_id=m["session_id"],
        )
        for m in data["messages"]
    ]
    return schemas.ChatSessionResponse(
        id=data["id"],
        title=data["title"],
        created_at=data["created_at"],
        messages=messages_out,
    )


@router.delete("/chats/{session_id}")
def delete_chat_session(
    session_id: int,
    db: Session = Depends(database.get_db),
    current_user: models.User = Depends(get_current_user),
):
    deleted = delete_session(db, current_user.id, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Chat session not found")
    return {"status": "ok", "message": f"Chat session {session_id} permanently deleted"}
