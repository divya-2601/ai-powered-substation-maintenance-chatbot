"""Module for PDF and image OCR text extraction."""
from .ingestion import (
    extract_text_from_file as extract_text,
    extract_text_from_pdf,
    ocr_page_image,
    ocr_with_gemini,
)

__all__ = ["extract_text", "extract_text_from_pdf", "ocr_page_image", "ocr_with_gemini"]
