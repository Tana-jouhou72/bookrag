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
    project_dir = Path(__file__).resolve().parent.parent
    book_dir = project_dir / "data" / "book"

    # Ask for the PDF
    user_input = input("PDF path (or file name in data/book): ").strip().strip('"\'')
    pdf_path = Path(user_input).expanduser()

    # If only a file name was given (e.g. "ch9.pdf"), look in data/book
    if not pdf_path.is_absolute():
        pdf_path = book_dir / pdf_path

    pdf_path = pdf_path.resolve()

    if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
        print(f"Not a PDF file: {pdf_path}")
        raise SystemExit(1)

    # Process PDF
    all_chunks = chunk_pdf(pdf_path, 500, 100)

    # Save chunks using the PDF filename
    pdf_name = pdf_path.stem

    output_dir = project_dir / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{pdf_name}_chunks.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(all_chunks, file, ensure_ascii=False, indent=2)

    print(f"Processed {pdf_path.name}: {len(all_chunks)} chunks")





#print("Total chunks:", len(all_chunks))
#print("First chunk page:", all_chunks[0]["page"])
#print("Last chunk page:", all_chunks[-1]["page"])
#print("Total pages:", len(load_pdf("/Users/tana/Desktop/study/projects/bookrag/data/book/ch9.pdf")))
#print(all_chunks[0].keys())