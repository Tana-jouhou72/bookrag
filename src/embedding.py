from sentence_transformers import SentenceTransformer
import json
from pathlib import Path
import numpy as np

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
    dir = Path("/Users/tana/Desktop/study/projects/bookrag/data/processed")

    with open(dir / "chunks.json", encoding="utf-8") as file:
        chunks = json.load(file)

    model = SentenceTransformer(MODEL_NAME, device="mps")
    embeddings = text_to_embedding(chunks, model)

    print("Chunks:", len(chunks), "Embeddings:", embeddings.shape)
    np.save(dir / "embeddings.npy", embeddings)