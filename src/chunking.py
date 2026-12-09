from pdf_loader import load_pdf
import json
from pathlib import Path

def chunk_text(text, chunk_size, overlap):
    chunks = []
    start = 0
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        chunks.append(chunk)

        start = start + (chunk_size - overlap)

    return chunks

def chunk_pdf(pdf_path, chunk_size, overlap):
    pages = load_pdf(pdf_path)
    all_chunks = []
    for i in range(len(pages)):
        text = pages[i]["text"]
        chunks = chunk_text(text, chunk_size, overlap)

        for chunk in chunks:
            all_chunks.append({"page": pages[i]["page"], "text": chunk})

    return all_chunks

if __name__ == "__main__":
    all_chunks = chunk_pdf("/Users/tana/Desktop/study/projects/bookrag/data/book/ch9.pdf", 500, 100)

    output_dir = Path("/Users/tana/Desktop/study/projects/bookrag/data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "chunks.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(all_chunks, file, ensure_ascii=False, indent=2)





#print("Total chunks:", len(all_chunks))
#print("First chunk page:", all_chunks[0]["page"])
#print("Last chunk page:", all_chunks[-1]["page"])
#print("Total pages:", len(load_pdf("/Users/tana/Desktop/study/projects/bookrag/data/book/ch9.pdf")))
#print(all_chunks[0].keys())