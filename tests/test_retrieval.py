"""
Tests for the retrieval module. Assumes the FAISS index already exists
at models/job_index — built by scripts/build_index.py.
"""
from app.retrieval import search_jobs


def test_search_returns_requested_number_of_results():
    results = search_jobs("Python developer with SQL experience", top_k=3)
    assert len(results) == 3


def test_search_results_have_expected_fields():
    results = search_jobs("machine learning and PyTorch", top_k=1)
    top_result = results[0]
    assert "id" in top_result
    assert "title" in top_result
    assert "score" in top_result


def test_nlp_query_ranks_nlp_job_highly():
    """
    A query full of RAG/LangChain/FAISS terms should surface the NLP
    Engineer posting near the top — this is what proves semantic
    matching is actually working, not just keyword luck.
    """
    results = search_jobs(
        "Building RAG chatbots with LangChain, FAISS, and vector databases",
        top_k=3,
    )
    top_ids = [r["id"] for r in results]
    assert "job_005" in top_ids