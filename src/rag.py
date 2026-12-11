import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer
from device import get_device
from retrieval import retrieve_chunks, MODEL_NAME, COLLECTION_NAME
from generation import generate_answer

TOP_K = 6


def answer_question(question, model, collection, document=None, top_k=TOP_K):
    # Full RAG pipeline for one question: retrieve -> generate
    results = retrieve_chunks(question, model, collection, top_k=top_k, document=document)

    if not results:
        return "No matching chunks found.", []

    answer = generate_answer(question, results)
    return answer, results


def print_sources(results):
    print("\nSources:")
    for i, result in enumerate(results, start=1):
        print(f"[{i}] {result['document']} page {result['page']} "
              f"(similarity {result['similarity']:.3f})")


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent.parent

    # Load everything ONCE
    print("Loading...")
    client = chromadb.PersistentClient(path=str(project_dir / "chroma_db"))
    collection = client.get_collection(name=COLLECTION_NAME)
    model = SentenceTransformer(MODEL_NAME, device=get_device())
    print(f"Ready: {collection.count()} chunks loaded.")

    document = input("Search in which PDF? (e.g. ch9.pdf, Enter = all): ").strip() or None
    print("Ask a question (or type 'q' to quit).")

    # Ask as many questions as you want
    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() in ("q", "quit", "exit"):
            print("Bye!")
            break
        if not question:
            continue

        print("Thinking...\n")
        answer, results = answer_question(question, model, collection, document)

        print("Answer:\n" + answer)
        if results:
            print_sources(results)