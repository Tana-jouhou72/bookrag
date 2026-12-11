import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer
from device import get_device

MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "book_chunks"


def retrieve_chunks(question, model, collection, top_k=3, document=None):

    # 1. Convert question into an embedding, shape (384,)
    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    # 2. Search ChromaDB (replaces dot product + argsort)
    query_args = {
        "query_embeddings": [question_embedding.tolist()],  # list of 1 query
        "n_results": top_k,
    }
    if document is not None:
        query_args["where"] = {"document": document}  # e.g. "ch9.pdf"

    result = collection.query(**query_args)

    # 3. Take [0] = results for our one question
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    # 4. Build results in the same format as before
    results = []
    for text, metadata, distance in zip(documents, metadatas, distances):
        results.append({
            "document": metadata["document"],
            "page": metadata["page"],
            "text": text,
            "similarity": 1 - distance,  # cosine distance -> similarity
        })

    # 5. Return results
    return results


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent.parent
    database_path = project_dir / "chroma_db"

    # Connect to the existing database
    client = chromadb.PersistentClient(path=str(database_path))
    collection = client.get_collection(name=COLLECTION_NAME)
    print(f"Connected: {collection.count()} chunks in '{COLLECTION_NAME}'")

    # Load model once
    model = SentenceTransformer(MODEL_NAME, device=get_device())

    question = input("Question: ").strip()
    document = input("Search in which PDF? (e.g. ch9.pdf, Enter = all): ").strip()

    results = retrieve_chunks(
        question,
        model,
        collection,
        top_k=6,
        document=document or None,  # empty input -> search all PDFs
    )

    if not results:
        print("No results. Check the PDF name.")

    for i, result in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("Source:", result["document"], "page", result["page"])
        print(f"Similarity: {result['similarity']:.3f}")
        print("Text:", result["text"][:300])