"""
Retrieval logic: loads the pre-built FAISS index and searches it.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import get_settings

settings = get_settings()
INDEX_PATH = Path("models/job_index")

_vector_store: FAISS | None = None


def get_vector_store() -> FAISS:
    """
    Lazily loads the FAISS index into memory once, then reuses it.
    Avoids reloading the index (and re-initializing the embedding model)
    on every single search call.
    """
    global _vector_store
    if _vector_store is None:
        embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
        _vector_store = FAISS.load_local(
            str(INDEX_PATH),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    return _vector_store


def search_jobs(query_text: str, top_k: int = 3) -> list[dict]:
    """
    Given a resume (or any text), return the top_k most similar job postings.
    Returns a list of dicts with id, title, and similarity score.
    """
    vector_store = get_vector_store()
    results = vector_store.similarity_search_with_score(query_text, k=top_k)

    matches = []
    for doc, score in results:
        matches.append({
            "id": doc.metadata.get("id"),
            "title": doc.metadata.get("title"),
            "score": float(score),
        })
    return matches


if __name__ == "__main__":
    # Quick manual test — run: python app/retrieval.py
    sample_resume = (
        "Experienced in PyTorch, building RAG chatbots with LangChain and FAISS, "
        "deploying models with FastAPI and Docker."
    )
    results = search_jobs(sample_resume, top_k=3)
    for r in results:
        print(r)