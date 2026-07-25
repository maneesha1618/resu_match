"""
Builds a FAISS index from the job postings dataset.

Run this manually whenever the dataset changes:
    python scripts/build_index.py

This is a one-off script, not part of the live API — that's why it lives
in scripts/ instead of app/.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import json

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from app.config import get_settings

settings = get_settings()

DATA_PATH = Path("data/processed/sample_jobs.json")
INDEX_PATH = Path("models/job_index")


def load_job_postings() -> list[Document]:
    """Turn each job posting into a LangChain Document with metadata."""
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        jobs = json.load(f)

    documents = []
    for job in jobs:
        text = f"{job['title']}. {job['description']}"
        doc = Document(page_content=text, metadata={"id": job["id"], "title": job["title"]})
        documents.append(doc)
    return documents


def build_index() -> None:
    print(f"Loading job postings from {DATA_PATH} ...")
    documents = load_job_postings()
    print(f"Loaded {len(documents)} job postings.")

    print(f"Loading embedding model: {settings.embedding_model} ...")
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)

    print("Building FAISS index ...")
    vector_store = FAISS.from_documents(documents, embeddings)

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(INDEX_PATH))
    print(f"Index saved to {INDEX_PATH}")


if __name__ == "__main__":
    build_index()