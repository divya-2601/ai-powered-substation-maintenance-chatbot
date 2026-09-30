import re
from .ingestion import qdrant, COLLECTION_NAME, embedder, bm25_index, bm25_tokenize

def is_near_duplicate(text1: str, text2: str, threshold: float = 0.70) -> bool:
    """Check Jaccard word set similarity between two text chunks."""
    s1 = set(bm25_tokenize(text1))
    s2 = set(bm25_tokenize(text2))
    if not s1 or not s2:
        return False
    intersection = len(s1.intersection(s2))
    union = len(s1.union(s2))
    return (intersection / union) >= threshold

def hybrid_search(query: str, top_k: int = 5):
    """
    Enhanced Hybrid Search (Dense + Sparse RRF):
    1. Dense semantic search via Qdrant.
    2. Sparse keyword search via BM25 with clean tokenization.
    3. Reciprocal Rank Fusion (RRF) with per-retriever deduplication.
    4. Near-identical chunk deduplication (Requirement 2).
    5. Specific equipment/model focus and minimum RRF score filtering (Requirement 3 & 4).
    """
    # 1. Dense search
    query_vector = embedder.encode(query).tolist()
    dense_response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=30
    )
    dense_results = dense_response.points
    
    # 2. Sparse search (BM25) with lowercased, stopword-filtered tokenization
    sparse_results = []
    if bm25_index.bm25:
        tokenized_query = bm25_tokenize(query)
        if not tokenized_query:
            tokenized_query = query.lower().split()
        scores = bm25_index.bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:30]
        sparse_results = [(bm25_index.metadata[i], scores[i]) for i in top_indices if scores[i] > 0]
        
    # 3. Reciprocal Rank Fusion (RRF) with per-retriever deduplication
    k = 60
    rrf_map = {}

    seen_dense = set()
    for rank, res in enumerate(dense_results):
        txt = res.payload.get("text", "").strip()
        if txt in seen_dense:
            continue
        seen_dense.add(txt)
        if txt not in rrf_map:
            rrf_map[txt] = {"score": 0.0, "payload": res.payload, "dense_rank": rank, "sparse_rank": None}
        else:
            rrf_map[txt]["dense_rank"] = rank

    seen_sparse = set()
    for rank, (meta, sc) in enumerate(sparse_results):
        txt = meta.get("text", "").strip()
        if txt in seen_sparse:
            continue
        seen_sparse.add(txt)
        if txt not in rrf_map:
            rrf_map[txt] = {"score": 0.0, "payload": meta, "dense_rank": None, "sparse_rank": rank}
        else:
            rrf_map[txt]["sparse_rank"] = rank

    # Compute final RRF scores
    for txt, entry in rrf_map.items():
        if entry["dense_rank"] is not None:
            entry["score"] += 1.0 / (k + entry["dense_rank"] + 1)
        if entry["sparse_rank"] is not None:
            entry["score"] += 1.0 / (k + entry["sparse_rank"] + 1)

    ranked = sorted(rrf_map.values(), key=lambda x: x["score"], reverse=True)

    if not ranked:
        return []

    # 4. Deduplicate near-identical chunks (Requirement 2)
    deduped = []
    for item in ranked:
        text = item["payload"].get("text", "")
        duplicate = False
        for kept in deduped:
            kept_text = kept["payload"].get("text", "")
            same_doc_page = (
                item["payload"].get("filename") == kept["payload"].get("filename")
                and item["payload"].get("page") == kept["payload"].get("page")
            )
            # If same page and high text overlap, or overall near-duplicate across chunks
            if same_doc_page and is_near_duplicate(text, kept_text, 0.60):
                duplicate = True
                break
            if is_near_duplicate(text, kept_text, 0.75):
                duplicate = True
                break
        if not duplicate:
            deduped.append(item)

    # 5. Domain & Specific Model Focus / Minimum RRF Score Filtering (Requirement 3 & 4)
    # Check if query targets a specific equipment model/identifier (e.g., TX-200, 3AH3, etc.)
    q_lower = query.lower()
    model_match = re.search(r"\b[a-zA-Z]{1,4}-\d{2,4}[a-zA-Z]?\b|\b\d{1,4}[a-zA-Z]{1,4}\b", q_lower)
    target_entity = model_match.group(0) if model_match else None

    if target_entity:
        target_doc_chunks = [
            item for item in deduped
            if target_entity in item["payload"].get("filename", "").lower()
            or target_entity in item["payload"].get("text", "").lower()
        ]
        if target_doc_chunks:
            # Query explicitly targets a specific model that was found: return matching chunks specifically
            return [item["payload"] for item in target_doc_chunks[:top_k]]

    # General query: filter out tail chunks whose RRF score is significantly below the top score
    max_score = deduped[0]["score"]
    min_score = max(0.015, max_score * 0.65)
    filtered = [item for item in deduped if item["score"] >= min_score]
    if not filtered and deduped:
        filtered = [deduped[0]]

    return [item["payload"] for item in filtered[:top_k]]
