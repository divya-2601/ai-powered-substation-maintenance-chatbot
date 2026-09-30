# Intelligent Chatbot to Answer Queries Pertaining to Various Maintenance Processes within Substation

This project implements a RAG-based chatbot using the Gemini API, designed for substation electricians.

## Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in the required variables.
3. Run the application:
   ```bash
   uvicorn backend.app.main:app --reload
   ```

## Training Pipeline

The training pipeline generates a synthetic Q&A dataset from raw PDFs, fine-tunes the embedding model, evaluates it, and trains machine learning models for tabular fault detection and classification.

Run the scripts in the following order:

1. **Generate Q&A Dataset:**
   Reads PDFs from `data/raw_docs`, chunks them, and uses the Gemini model to generate synthetic QA pairs. Scanned pages are processed via Gemini Vision.
   ```bash
   python -m training.generate_qa
   ```

2. **Fine-tune Embedder:**
   Fine-tunes the embedding model using `sentence-transformers` on 90% of the generated QA pairs.
   ```bash
   python -m training.finetune_embedder
   ```

3. **Evaluate Embedder:**
   Compares the base and fine-tuned embedders on the 10% test split, evaluating Recall@5 and MRR.
   ```bash
   python -m training.evaluate
   ```

4. **Train Fault Classifiers:**
   Trains tabular ML models (Random Forest and XGBoost) for binary fault detection and multi-class fault classification using data from `data/tabular/`.
   ```bash
   python -m training.train_fault_classifier
   ```
