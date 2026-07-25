"""
ResuMatch API — entrypoint.

Step 1 scope: app skeleton + health check + API key auth stub.
Retrieval, inference, and scoring routes are added in later steps.
"""
from fastapi import Depends, FastAPI, Header, HTTPException, status
from app.schemas import HealthResponse, MatchRequest, MatchResponse
from app.scoring import score_resume
from app.config import get_settings
from app.schemas import HealthResponse

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Resume-to-job matching engine — RAG + fine-tuned LLM.",
)


def verify_api_key(x_api_key: str = Header(default="")) -> None:
    """Simple header-based auth. Swapped for OAuth/JWT later if ever needed."""
    if x_api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )


@app.get(f"{settings.api_v1_prefix}/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    """Unauthenticated liveness check — used by deploy platforms and uptime monitors."""
    return HealthResponse(status="ok", app_env=settings.app_env)


@app.get(f"{settings.api_v1_prefix}/ready", response_model=HealthResponse, tags=["system"])
def ready(_: None = Depends(verify_api_key)) -> HealthResponse:
    """Authenticated readiness check — confirms API key wiring works end to end."""
    return HealthResponse(status="ready", app_env=settings.app_env)

@app.post(f"{settings.api_v1_prefix}/match", response_model=MatchResponse, tags=["match"])
def match(request: MatchRequest, _: None = Depends(verify_api_key)) -> MatchResponse:
    """Given a resume and job description, returns fit score + rewrite suggestions."""
    result = score_resume(request.resume_text, request.job_description)
    return MatchResponse(**result)
