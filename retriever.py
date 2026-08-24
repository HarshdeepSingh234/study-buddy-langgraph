import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer ,CrossEncoder

# Load Model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
#cross encoder
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# Load FAISS
index = faiss.read_index(
    "study_index.faiss"
)

# Load Chunks
with open(
    "chunks.pkl",
    "rb"
) as f:
    chunks = pickle.load(f)


def retrieve(query, k=10):

    print("\n" + "="*60)
    print("QUERY:", query)
    print("="*60)

    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    D, I = index.search(query_embedding, k)

    retrieved_chunks = [
        chunks[i]
        for i in I[0]
    ]

    print("\nFAISS TOP 10 RESULTS:")
    print("-"*60)

    for rank, (idx, dist) in enumerate(zip(I[0], D[0]), start=1):
        print(f"\nRank {rank}")
        print(f"Distance: {dist:.4f}")
        print(f"Source: {chunks[idx]['source']}")
        print(f"Page: {chunks[idx]['page']}")
        print(f"Preview: {chunks[idx]['content'][:200]}")

    pairs = [
        (query, chunk["content"])
        for chunk in retrieved_chunks
    ]

    scores = reranker.predict(pairs)

    chunk_score_pairs = list(
        zip(retrieved_chunks, scores)
    )

    chunk_score_pairs.sort(
        key=lambda x: x[1],
        reverse=True
    )

    print("\n")
    print("="*60)
    print("RERANKED RESULTS")
    print("="*60)

    for rank, (chunk, score) in enumerate(chunk_score_pairs, start=1):
        print(f"\nRank {rank}")
        print(f"Score: {score:.4f}")
        print(f"Source: {chunk['source']}")
        print(f"Page: {chunk['page']}")
        print(f"Preview: {chunk['content'][:200]}")

    reranked_chunks = [
        pair[0]
        for pair in chunk_score_pairs[:3]
    ]

    return reranked_chunks
