**English** | [日本語](README.ja.md)

# BookRAG 📚

Ask questions about technical book chapters (PDF) and get answers **with the source PDF and page number**, running fully locally.

I built this to review *Hands-On Machine Learning with Scikit-Learn and PyTorch* (Aurélien Géron): when I forget a concept, I ask BookRAG instead of searching through the chapters by hand.

![Demo](docs/demo.png)

## How it works

```
PDF ──► page text ──► chunks ──► embeddings ──► ChromaDB
                                                    │
Question ──► question embedding ──► top-k search ◄──┘
                                          │
                          retrieved chunks + question
                                          │
                                 Qwen 3.5 9B (Ollama)
                                          │
                           Answer + [ch9.pdf p.17] citations
```

1. **Load** – extract text page by page with PyMuPDF.
2. **Chunk** – split each page into 500-character chunks with 100-character overlap, keeping the page number.
3. **Embed** – convert each chunk into a 384-dimensional vector with `all-MiniLM-L6-v2`.
4. **Store** – save vectors, text, and metadata (PDF name, page) in a persistent ChromaDB collection (cosine distance).
5. **Retrieve** – embed the question and find the 6 most similar chunks (optionally filtered to one PDF).
6. **Generate** – a local LLM answers using only the retrieved chunks and cites the page for each statement.

## Tech stack

| Part | Tool |
|---|---|
| PDF text extraction | PyMuPDF |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB |
| LLM | Qwen 3.5 9B via Ollama (runs locally) |
| Language | Python |

## Evaluation

I wrote 20 test questions for Chapter 9, each with the page(s) that contain the answer, and measured how often retrieval finds the right page (searching across all PDFs).

| Metric | Score |
|---|---|
| Hit@1 | 85% (17/20) |
| Hit@3 | 100% (20/20) |
| Hit@6 | 100% (20/20) |
| MRR | 0.917 |

*Settings: all-MiniLM-L6-v2, chunk size 500 / overlap 100, top_k = 6.*

The three questions not ranked first still had the correct page at rank 2–3. In those cases, the top result shared vocabulary with the question but was about a related topic (e.g. "multiclass" mentioned in the perceptron section), which is a typical weakness of embedding search.

## Project structure

```
bookrag/
├── src/
│   ├── pdf_loader.py          # PDF → list of {page, text}
│   ├── chunking.py            # pages → overlapping chunks (saved as JSON)
│   ├── embedding.py           # chunks → embeddings (saved as .npy)
│   ├── ingest.py              # chunks + embeddings → ChromaDB
│   ├── retrieval.py           # question → top-k chunks
│   ├── generation.py          # chunks + question → LLM answer
│   ├── rag.py                 # interactive question loop
│   └── evaluate_retrieval.py  # Hit@k / MRR evaluation
├── eval/
│   └── ch9_questions.json     # test questions with expected pages
└── requirements.txt
```

## How to run

**Requirements:** Python 3.11+, [Ollama](https://ollama.com) with the Qwen model pulled.

```bash
git clone https://github.com/Tana-jouhou72/bookrag.git
cd bookrag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3.5:9b
```

Put your PDFs in `data/book/` (the book PDFs are not included in this repo for copyright reasons), then process each PDF:

```bash
python src/chunking.py    # enter: ch9.pdf
python src/embedding.py   # enter: ch9
python src/ingest.py      # enter: ch9
```

Ask questions:

```bash
python src/rag.py
```

Evaluate retrieval:

```bash
python src/evaluate_retrieval.py
```

## What I learned

- How a RAG pipeline fits together, and that **retrieval quality limits answer quality**: with a typo in the question or too few chunks (top_k = 3), the LLM got incomplete context and gave weaker answers.
- How embeddings and cosine similarity work, and how ChromaDB returns cosine *distance* (similarity = 1 − distance).
- Why a strict prompt matters: telling the model to use only the context and to say when the answer is missing keeps it from inventing facts.
- Measuring instead of guessing: a small evaluation set made it possible to compare settings with numbers.
- Git workflow with feature branches and pull requests.

## Possible improvements

- Token- or sentence-based chunking instead of fixed character counts
- Remove near-duplicate chunks from the same page in the results
- Skip PDFs that were already processed, and re-process changed ones
- Show printed book page numbers instead of PDF page indices
- A simple web UI (e.g. Streamlit)
