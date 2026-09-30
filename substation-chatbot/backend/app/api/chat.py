"""
API endpoints for chat functionality.
"""
from fastapi import APIRouter

router = APIRouter()

@router.post("/chat")
def chat():
    pass
