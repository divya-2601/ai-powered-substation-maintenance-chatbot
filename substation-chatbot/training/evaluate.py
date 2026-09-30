import os
import json
import torch
import numpy as np
from sentence_transformers import SentenceTransformer, util
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
FINETUNED_DIR = "models/embedder_finetuned/"
TEST_PAIRS_FILE = os.path.join(FINETUNED_DIR, "test_pairs.jsonl")

def evaluate(model_name, model, test_pairs):
    questions = [p["question"] for p in test_pairs]
    # Keep unique chunks to form a retrieval corpus
    corpus = list(set([p["positive_chunk"] for p in test_pairs]))
    corpus_dict = {chunk: i for i, chunk in enumerate(corpus)}
    
    print(f"Encoding {len(corpus)} corpus chunks with {model_name}...")
    corpus_embeddings = model.encode(corpus, convert_to_tensor=True, show_progress_bar=True)
    
    print(f"Encoding {len(questions)} questions with {model_name}...")
    question_embeddings = model.encode(questions, convert_to_tensor=True, show_progress_bar=True)
    
    # Compute cosine similarities
    hits = util.semantic_search(question_embeddings, corpus_embeddings, top_k=5)
    
    mrr_sum = 0.0
    recall_at_5_hits = 0
    
    for i, (q_hits, pair) in enumerate(zip(hits, test_pairs)):
        true_chunk = pair["positive_chunk"]
        true_idx = corpus_dict[true_chunk]
        
        hit_indices = [hit['corpus_id'] for hit in q_hits]
        
        if true_idx in hit_indices:
            recall_at_5_hits += 1
            rank = hit_indices.index(true_idx) + 1
            mrr_sum += 1.0 / rank
            
    recall_at_5 = recall_at_5_hits / len(test_pairs)
    mrr = mrr_sum / len(test_pairs)
    
    return recall_at_5, mrr

def main():
    if not os.path.exists(TEST_PAIRS_FILE):
        print(f"Test pairs file {TEST_PAIRS_FILE} not found. Train the embedder first.")
        return
        
    test_pairs = []
    with open(TEST_PAIRS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_pairs.append(json.loads(line))
                
    print(f"Loaded {len(test_pairs)} test pairs.")
    
    # Evaluate Base Model
    base_model = SentenceTransformer(EMBEDDING_MODEL)
    base_r5, base_mrr = evaluate("Base Model", base_model, test_pairs)
    
    # Evaluate Fine-tuned Model
    if os.path.exists(FINETUNED_DIR):
        finetuned_model = SentenceTransformer(FINETUNED_DIR)
        ft_r5, ft_mrr = evaluate("Finetuned Model", finetuned_model, test_pairs)
    else:
        ft_r5, ft_mrr = 0.0, 0.0
        print("Finetuned model not found.")
        
    print("\nEvaluation Results:")
    print("-" * 50)
    print(f"{'Model':<20} | {'Recall@5':<10} | {'MRR':<10}")
    print("-" * 50)
    print(f"{'Base Model':<20} | {base_r5:.4f}     | {base_mrr:.4f}")
    if os.path.exists(FINETUNED_DIR):
        print(f"{'Finetuned Model':<20} | {ft_r5:.4f}     | {ft_mrr:.4f}")
    print("-" * 50)

if __name__ == "__main__":
    main()
