"""
Configuration settings for the application.
Loads environment variables from .env.
"""
import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
JWT_SECRET = os.getenv("JWT_SECRET", "supersecretkey123")
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))

QDRANT_PATH = os.getenv("QDRANT_PATH", "./data/qdrant_local")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "substation_docs")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", "./data/bm25_index.pkl")

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data/chatbot.db")

# Paths for models
FAULT_DETECT_MODEL = os.getenv("FAULT_DETECT_MODEL", "../models/fault_detect_clf.joblib")
FAULT_CLASS_MODEL = os.getenv("FAULT_CLASS_MODEL", "../models/fault_class_clf.joblib")
FINETUNED_EMBEDDER = os.getenv("FINETUNED_EMBEDDER", "../models/embedder_finetuned")
