"""
Pydantic models define the API contract. FastAPI uses these to validate
every request and response automatically — no manual input checking.
"""
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])
    app_env: str


class MatchRequest(BaseModel):
    resume_text: str = Field(..., min_length=20, description="Raw resume text")
    job_description: str = Field(..., min_length=20, description="Raw job description text")


class MatchResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    fit_score: float = Field(..., ge=0.0, le=1.0)
    missing_skills: list[str] = []
    rewrite_suggestions: list[str] = []
    model_version: str
    request_id: str