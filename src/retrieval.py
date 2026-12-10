
import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"

project_dir = Path(__file__).resolve().parent.parent

database_path = project_dir / "chroma_db"

client = chromadb.PersistentClient(
    path=str(database_path)
)

collection = client.get_collection(
    name="book_chunks"
)

def retrieve_chunks(question, model, chunks, embeddings, top_k=3):

    # 1. Convert question into an embedding
    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    # 2. Calculate similarity scores against all chunks
    similarities = np.dot(embeddings, question_embedding)

    # 3. Get indices of top_k highest scores
    top_indices = np.argsort(similarities)[::-1][:top_k]

    # 4. Retrieve matching chunks and similarity scores
    results = []

    for idx in top_indices:
        results.append({
            "page": chunks[idx]["page"],
            "text": chunks[idx]["text"],
            "similarity": float(similarities[idx])
        })

    # 5. Return results
    return results


if __name__ == "__main__":

    # Load model once
    model = SentenceTransformer(MODEL_NAME, device="mps")

    question = input("Question: ")

    results = retrieve_chunks(
        question,
        model,
        loaded_chunks,
        loaded_embeddings,
        top_k=3
    )

    for i, result in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("Page:", result["page"])
        print("Similarity:", result["similarity"])
        print("Text:", result["text"][:300])
