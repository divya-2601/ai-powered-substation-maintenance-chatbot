import os
import json
import random
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

load_dotenv()

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
QA_PAIRS_FILE = "data/qa_pairs/pairs.jsonl"
OUTPUT_DIR = "models/embedder_finetuned/"

def finetune():
    if not os.path.exists(QA_PAIRS_FILE):
        print(f"Error: {QA_PAIRS_FILE} not found. Run generate_qa.py first.")
        return
        
    print(f"Loading base model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    # Load dataset
    pairs = []
    with open(QA_PAIRS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    data = json.loads(line)
                    pairs.append((data["question"], data["positive_chunk"]))
                except json.JSONDecodeError:
                    continue
                    
    if not pairs:
        print("No valid pairs found.")
        return
        
    # Split 90/10
    random.seed(42)
    random.shuffle(pairs)
    split_idx = int(len(pairs) * 0.9)
    train_pairs = pairs[:split_idx]
    test_pairs = pairs[split_idx:]
    
    print(f"Train size: {len(train_pairs)}, Test size: {len(test_pairs)}")
    
    # Save test pairs for evaluation
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "test_pairs.jsonl"), "w", encoding="utf-8") as f:
        for q, p in test_pairs:
            f.write(json.dumps({"question": q, "positive_chunk": p}) + "\n")
    
    # Create InputExamples
    train_examples = [InputExample(texts=[q, p]) for q, p in train_pairs]
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
    
    # Use MultipleNegativesRankingLoss
    train_loss = losses.MultipleNegativesRankingLoss(model=model)
    
    print("Starting fine-tuning...")
    # Fine-tune the model
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=1,
        warmup_steps=100,
        show_progress_bar=True,
        output_path=OUTPUT_DIR
    )
    print(f"Model saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    finetune()
