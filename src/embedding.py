from sentence_transformers import SentenceTransformer
import json
from pathlib import Path
import numpy as np
from device import get_device

MODEL_NAME = "all-MiniLM-L6-v2"

def text_to_embedding(chunks, model):
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    return embeddings

if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent.parent
    processed_dir = project_dir / "data" / "processed"

    # Ask which PDF's chunks to embed
    pdf_name = input("PDF name (without extension): ").strip()

    chunks_path = processed_dir / f"{pdf_name}_chunks.json"
    embeddings_path = processed_dir / f"{pdf_name}_embeddings.npy"

    # Check if chunks file exists
    if not chunks_path.exists():
        print(f"Chunks file not found: {chunks_path}")
        raise SystemExit(1)

    # Load chunks
    with open(chunks_path, encoding="utf-8") as file:
        chunks = json.load(file)

    # Load model and generate embeddings
    model = SentenceTransformer(MODEL_NAME, device=get_device())
    embeddings = text_to_embedding(chunks, model)

    print("Chunks:", len(chunks), "Embeddings:", embeddings.shape)

    # Save embeddings
    np.save(embeddings_path, embeddings)

    print(f"Saved embeddings: {embeddings_path.name}")