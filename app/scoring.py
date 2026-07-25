"""
Combines retrieval (FAISS job matching) and inference (fine-tuned rewrite
generation) into the final response the /match endpoint returns.
"""
import uuid

from app.retrieval import search_jobs
from app.inference import generate_rewrite


def score_resume(resume_text: str, job_description: str) -> dict:
    """
    Given a resume and a job description, returns a fit score, missing
    skills (currently derived from retrieval), and a rewritten version
    of the resume text.
    """
    # Retrieval: how well does this resume match similar job postings?
    job_matches = search_jobs(resume_text, top_k=3)

    # Lower FAISS distance = better match. Convert to a rough 0-1 fit score.
    best_distance = job_matches[0]["score"] if job_matches else 2.0
    fit_score = max(0.0, min(1.0, 1 - (best_distance / 2)))

    # Generation: rewrite the resume text using the fine-tuned model
    rewrite = generate_rewrite(resume_text, max_new_tokens=60)

    return {
        "fit_score": round(fit_score, 2),
        "missing_skills": [job["title"] for job in job_matches[1:]],
        "rewrite_suggestions": [rewrite],
        "model_version": "phi3-mini-qlora-v1",
        "request_id": str(uuid.uuid4()),
    }