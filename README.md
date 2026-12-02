# AI-Powered Maintenance Chatbot for Electrical Substations (SubBot)

SubBot is a Retrieval-Augmented Generation (RAG) and Fault Diagnosis assistant built for electrical substation maintenance engineers and technicians.

## Architecture

- **Frontend (`app.py`)**: Streamlit UI with chat history, document upload/management, source/page citations, safety warning callouts, JWT account authentication, and an interactive three-phase fault diagnosis panel.
- **Backend (`backend/`)**:
  - `backend/services/`: Shared service layer (`auth_service.py`, `chat_service.py`, `document_service.py`) used directly by Streamlit on Streamlit Community Cloud (no separate FastAPI server required), or optionally over HTTP via `BACKEND_API_URL`.
  - `backend/app/rag/`: Hybrid RAG pipeline combining **Qdrant** dense vector search (`BAAI/bge-small-en-v1.5`, 384d) + **BM25** sparse keyword retrieval fused with **Reciprocal Rank Fusion (RRF)**, **PyMuPDF/PyPDF** text extraction, **Gemini Vision OCR** for scanned pages/images, and **Gemini** answer generation with document & page citations.
  - `backend/app/ml/fault_diagnosis.py`: Random Forest fault detector and XGBoost multi-class fault classifier on three-phase currents (`Ia, Ib, Ic`) and voltages (`Va, Vb, Vc`).
  - `backend/app/main.py`: Optional FastAPI REST API exposing `/auth/*`, `/chat`, `/documents`, `/chats`, `/health`.

## Project Structure

```text
ai-powered-substation-maintenance-chatbot/
├── app.py                     # Root Streamlit entry point
├── requirements.txt           # Deployment Python dependencies
├── .streamlit/
│   ├── config.toml            # Streamlit server & theme settings
│   └── secrets.toml.example   # Template for Streamlit Cloud Secrets
├── .env.example               # Template for local environment variables
├── backend/
│   ├── app/                   # Config, DB models, FastAPI, ML, RAG modules
│   └── services/              # Shared auth, chat, and document services
├── data/
│   ├── sample_docs/           # Bundled substation maintenance PDFs
│   └── tabular/               # Fault detection & classification datasets
├── eval/                      # Evaluation scripts
└── training/                  # QA generation, embedder fine-tuning, ML training
```

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app pointing to:
   - **Repository**: `divya-2601/ai-powered-substation-maintenance-chatbot`
   - **Main file path**: `app.py`
3. Open **App Settings -> Secrets** and configure:

```toml
GOOGLE_API_KEY = "your_google_gemini_api_key"
QDRANT_URL = "https://your-cluster-id.cloud.qdrant.io:6333"
QDRANT_API_KEY = "your_qdrant_cloud_api_key"
COLLECTION_NAME = "substation_docs"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
GEMINI_MODEL = "gemini-3.8-flash"
JWT_SECRET = "a-strong-random-secret-key"
```

4. Deploy. On first startup, you can upload your substation PDFs in the **Knowledge Base PDFs** tab or load the bundled sample manuals into Qdrant Cloud. BM25 automatically syncs from Qdrant Cloud across restarts so uploaded documents are never lost.

## Local Development

```bash
python -m venv venv
# Windows: venv\Scripts\activate | Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill in GOOGLE_API_KEY (and optionally QDRANT_URL / QDRANT_API_KEY)
streamlit run app.py
```

### Optional: Run FastAPI Backend Separately

```bash
uvicorn backend.app.main:app --reload --port 8000
```

Set `BACKEND_API_URL=http://localhost:8000` in `.env` if you want Streamlit to route requests through FastAPI instead of direct Python modules.
