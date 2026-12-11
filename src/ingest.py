
import chromadb
import json
import numpy as np
from pathlib import Path

# Project directory
project_dir = Path(__file__).resolve().parent.parent

# Processed files directory
processed_dir = project_dir / "data" / "processed"

# Ask which PDF to ingest
pdf_name = input("PDF name (without extension): ").strip()

# Build file paths
chunks_path = processed_dir / f"{pdf_name}_chunks.json"
embeddings_path = processed_dir / f"{pdf_name}_embeddings.npy"

# Validate files
if not chunks_path.exists():
    raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

if not embeddings_path.exists():
    raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")

# Load chunks and embeddings
with open(chunks_path, encoding="utf-8") as file:
    chunks = json.load(file)

embeddings = np.load(embeddings_path)

# Check data consistency
if len(chunks) != len(embeddings):
    raise ValueError("Number of chunks and embeddings do not match")

# Connect to ChromaDB
database_path = project_dir / "chroma_db"
client = chromadb.PersistentClient(path=str(database_path))

collection = client.get_or_create_collection(
    name="book_chunks",
    metadata={"hnsw:space": "cosine"}
)

# Prepare records
document_name = f"{pdf_name}.pdf"
document_id = pdf_name

ids = [
    f"{document_id}_chunk_{i}"
    for i in range(len(chunks))
]

documents = [
    chunk["text"]
    for chunk in chunks
]

metadatas = [
    {
        "page": chunk["page"],
        "document": document_name,
        "document_id": document_id
    }
    for chunk in chunks
]

# Insert or update records
collection.upsert(
    ids=ids,
    embeddings=embeddings.tolist(),
    documents=documents,
    metadatas=metadatas
)

print(f"Successfully ingested: {document_name}")
print(f"Chunks processed: {len(chunks)}")
print(f"Total records in ChromaDB: {collection.count()}")
