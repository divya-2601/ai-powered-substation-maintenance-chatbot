"""
API endpoints for document upload and processing.
"""
from fastapi import APIRouter

router = APIRouter()

@router.post("/upload")
def upload_document():
    pass
