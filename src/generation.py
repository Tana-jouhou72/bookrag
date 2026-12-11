import chromadb
import ollama
from pathlib import Path
from sentence_transformers import SentenceTransformer
from device import get_device
from retrieval import retrieve_chunks, MODEL_NAME, COLLECTION_NAME

LLM_MODEL = "qwen3.5:9b" 

SYSTEM_PROMPT = """You are a study assistant for the book "Hands-On Machine Learning".
Answer the question using ONLY the context provided.
If the context does not contain the answer, say "I couldn't find this in the PDFs."
After each statement, cite the source like [ch9.pdf p.12].
Keep the answer clear and concise."""


def build_prompt(question, results):

    # 1. Turn each retrieved chunk into a numbered context block
    blocks = []
    for i, result in enumerate(results, start=1):
        block = f"[{i}] ({result['document']}, page {result['page']})\n{result['text']}"
        blocks.append(block)

    # 2. Join blocks with a blank line between them
    context = "\n\n".join(blocks)

    # 3. Combine context and question
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"

    return prompt


def generate_answer(question, results, llm_model=LLM_MODEL):

    # 1. Build the prompt from the retrieved chunks
    prompt = build_prompt(question, results)

    # 2. Send system instructions + prompt to the local LLM
    response = ollama.chat(
        model=llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        think=False,                    # skip Qwen's long "thinking" step
        options={"temperature": 0.2},   # low = sticks closer to the context
    )

    # 3. Return only the answer text
    return response["message"]["content"]


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent.parent
    database_path = project_dir / "chroma_db"

    # Connect to the existing database
    client = chromadb.PersistentClient(path=str(database_path))
    collection = client.get_collection(name=COLLECTION_NAME)

    # Load embedding model once
    model = SentenceTransformer(MODEL_NAME, device=get_device())

    question = input("Question: ").strip()
    document = input("Search in which PDF? (e.g. ch9.pdf, Enter = all): ").strip()

    # Retrieval
    results = retrieve_chunks(
        question,
        model,
        collection,
        top_k=6,
        document=document or None,
    )

    if not results:
        print("No results. Check the PDF name.")
        raise SystemExit(1)

    # Generation
    print("\nGenerating answer...\n")
    answer = generate_answer(question, results)

    print("Answer:\n" + answer)

    # Always show where the context came from
    print("\nSources:")
    for i, result in enumerate(results, start=1):
        print(f"[{i}] {result['document']} page {result['page']} "
              f"(similarity {result['similarity']:.3f})")