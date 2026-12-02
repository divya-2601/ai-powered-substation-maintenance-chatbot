from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

# --- Auth ---
class UserCreate(BaseModel):
    username: str
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str

class UserResponse(BaseModel):
    id: int
    username: str
    class Config:
        from_attributes = True

# --- Chat ---
class MessageCreate(BaseModel):
    content: str
    session_id: Optional[int] = None

class Source(BaseModel):
    file: str
    page: str
    class Config:
        from_attributes = True

class MessageResponse(BaseModel):
    id: int
    role: str
    content: str
    sources: Optional[List[Source]] = None
    created_at: datetime
    session_id: int
    class Config:
        from_attributes = True

class ChatSessionResponse(BaseModel):
    id: int
    title: str
    created_at: datetime
    messages: Optional[List[MessageResponse]] = []
    class Config:
        from_attributes = True

# --- Documents ---
class DocumentResponse(BaseModel):
    id: int
    filename: str
    file_type: str
    indexed: bool
    created_at: datetime
    class Config:
        from_attributes = True
