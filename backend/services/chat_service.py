import re
from typing import List, Dict, Optional, Tuple
from sqlalchemy.orm import Session

from backend.app import models
from backend.app.rag.router import handle_chat
from backend.services.document_service import save_and_index_document


SOURCES_DELIMITER = "\n\nSources:\n"


def parse_message_content_and_sources(raw_content: str) -> Tuple[str, List[Dict]]:
    content = raw_content or ""
    sources: List[Dict] = []
    if SOURCES_DELIMITER in content:
        parts = content.split(SOURCES_DELIMITER, 1)
        content = parts[0].strip()
        for line in parts[1].strip().split("\n"):
            if line.startswith("- "):
                match = re.search(r"- (.*?) \(Page (.*?)\)$", line.strip())
                if match:
                    sources.append({"file": match.group(1), "page": match.group(2)})
    return content, sources


def get_user_sessions(db: Session, user_id: int) -> List[models.ChatSession]:
    return (
        db.query(models.ChatSession)
        .filter(models.ChatSession.user_id == user_id)
        .order_by(models.ChatSession.created_at.desc())
        .all()
    )


def get_session_messages(db: Session, user_id: int, session_id: int) -> Optional[Dict]:
    session = (
        db.query(models.ChatSession)
        .filter(models.ChatSession.id == session_id, models.ChatSession.user_id == user_id)
        .first()
    )
    if not session:
        return None

    messages_out = []
    for msg in session.messages:
        text, sources = parse_message_content_and_sources(msg.content)
        messages_out.append(
            {
                "id": msg.id,
                "role": msg.role,
                "content": text,
                "sources": sources,
                "created_at": msg.created_at,
                "session_id": msg.session_id,
            }
        )

    return {
        "id": session.id,
        "title": session.title,
        "created_at": session.created_at,
        "messages": messages_out,
    }


def delete_session(db: Session, user_id: int, session_id: int) -> bool:
    session = (
        db.query(models.ChatSession)
        .filter(models.ChatSession.id == session_id, models.ChatSession.user_id == user_id)
        .first()
    )
    if not session:
        return False
    db.query(models.Message).filter(models.Message.session_id == session.id).delete(
        synchronize_session=False
    )
    db.delete(session)
    db.commit()
    return True


def process_chat_message(
    db: Session,
    user_id: int,
    content: str,
    session_id: Optional[int] = None,
    attached_filename: Optional[str] = None,
    attached_bytes: Optional[bytes] = None,
) -> Dict:
    if not session_id:
        title = (content[:28] + "...") if len(content) > 28 else content
        new_session = models.ChatSession(user_id=user_id, title=title or "New Chat")
        db.add(new_session)
        db.commit()
        db.refresh(new_session)
        session_id = new_session.id
    else:
        session = (
            db.query(models.ChatSession)
            .filter(models.ChatSession.id == session_id, models.ChatSession.user_id == user_id)
            .first()
        )
        if not session:
            raise ValueError("Session not found.")

    user_msg = models.Message(session_id=session_id, role="user", content=content)
    db.add(user_msg)
    db.commit()

    uploaded_filepath = None
    safe_filename = None
    if attached_filename and attached_bytes is not None:
        try:
            doc_info = save_and_index_document(
                db=db,
                user_id=user_id,
                filename=attached_filename,
                file_bytes=attached_bytes,
                prefix=f"chat_{session_id}",
            )
            uploaded_filepath = doc_info["filepath"]
            safe_filename = doc_info["filename"]
        except Exception as e:
            print(f"Error indexing chat-attached document: {e}")

    result = handle_chat(content, uploaded_filepath=uploaded_filepath, filename=safe_filename)
    answer_text = result.get("answer", "Error generating response.")
    sources = result.get("sources", [])

    full_content = answer_text
    if sources:
        full_content += SOURCES_DELIMITER + "\n".join(
            [f"- {s['file']} (Page {s['page']})" for s in sources]
        )

    asst_msg = models.Message(session_id=session_id, role="assistant", content=full_content)
    db.add(asst_msg)
    db.commit()
    db.refresh(asst_msg)

    return {
        "id": asst_msg.id,
        "role": "assistant",
        "content": answer_text,
        "sources": sources,
        "created_at": asst_msg.created_at,
        "session_id": session_id,
    }
