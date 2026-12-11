import json
import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer
from device import get_device
from retrieval import retrieve_chunks, MODEL_NAME, COLLECTION_NAME

TOP_K = 6
K_VALUES = [1, 3, TOP_K]   # report Hit@1, Hit@3, Hit@6


def first_hit_rank(results, document, pages):
    # Rank (1, 2, 3, ...) of the first result from the correct document + page.
    # Returns None if none of the results is correct.
    for rank, result in enumerate(results, start=1):
        if result["document"] == document and result["page"] in pages:
            return rank
    return None


def evaluate(questions, model, collection, top_k=TOP_K):
    ranks = []

    for item in questions:
        # Search ALL PDFs (no filter) = the realistic setting
        results = retrieve_chunks(item["question"], model, collection, top_k=top_k)
        rank = first_hit_rank(results, item["document"], item["pages"])
        ranks.append(rank)

        found = [f"p{r['page']}" for r in results]
        status = f"rank {rank}" if rank else "MISS"
        print(f"{status:>7} | expected p{item['pages']} | got {found} | {item['question']}")

    # Summary metrics
    n = len(ranks)
    print(f"\n{n} questions, top_k={top_k}")
    for k in K_VALUES:
        hits = sum(1 for r in ranks if r is not None and r <= k)
        print(f"Hit@{k}: {hits}/{n} = {hits / n:.0%}")

    mrr = sum(1 / r for r in ranks if r is not None) / n
    print(f"MRR: {mrr:.3f}")

    return ranks


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent.parent

    with open(project_dir / "eval" / "ch9_questions.json", encoding="utf-8") as file:
        questions = json.load(file)

    client = chromadb.PersistentClient(path=str(project_dir / "chroma_db"))
    collection = client.get_collection(name=COLLECTION_NAME)

    model = SentenceTransformer(MODEL_NAME, device=get_device())

    evaluate(questions, model, collection)
