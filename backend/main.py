"""
MEDISPHERE FastAPI Backend — Stage 2 Integration.

Endpoints:
    GET  /             — Root health check
    GET  /health       — Health status
    GET  /gate-info    — Tri-state gate metadata
    POST /query        — Medical evidence query (tri-state)
    GET  /patients     — Patient list with optional search
    GET  /patients/{id} — Single patient record

Response schema is backward-compatible: all new fields are Optional with defaults.
"""

from typing import List, Optional, Union
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from fastapi.middleware.cors import CORSMiddleware

from pipeline import MediRAGPipeline

from patient_data.patient_repository import (
    get_all_patients,
    get_patient,
    search_patients,
)


# ------------------------------------------------------------------
# Request / Response models
# ------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: Optional[str] = None
    query: Optional[str] = None


class CitationModel(BaseModel):
    pmid: str
    title: str
    abstract: str
    score: Optional[float] = None
    rank: Optional[int] = None


class ClaimItemModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    intervention: Optional[str] = None
    comparator: Optional[str] = None
    population: Optional[str] = None
    outcome: Optional[str] = None
    effect_direction: Optional[str] = None
    effect_measure: Optional[str] = None
    confidence_interval: Optional[str] = None
    p_value: Optional[Union[str, float, int]] = None
    study_design: Optional[str] = None
    sample_size: Optional[Union[int, str]] = None
    timepoint: Optional[str] = None
    supporting_text: Optional[str] = None
    source_pmid: Optional[str] = None
    source_title: Optional[str] = None


class ClaimSourceRefModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    pmid: Optional[str] = None
    title: Optional[str] = None


class ClaimComparisonDetailModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    decision: str
    confidence: Optional[str] = None
    reasons: List[str] = Field(default_factory=list)


class ClaimComparisonItemModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    source_a: ClaimSourceRefModel
    source_b: ClaimSourceRefModel
    claim_a: ClaimItemModel
    claim_b: ClaimItemModel
    comparison: ClaimComparisonDetailModel


class ClaimExtractionStatusModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    pmid: Optional[str] = None
    status: str
    reason: Optional[str] = None
    error: Optional[str] = None


class ClaimAnalysisModel(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: str
    reason: Optional[str] = None
    documents_analyzed: int = 0
    claims_extracted: int = 0
    claims: List[ClaimItemModel] = Field(default_factory=list)
    comparisons: List[ClaimComparisonItemModel] = Field(default_factory=list)
    extraction_status: List[ClaimExtractionStatusModel] = Field(default_factory=list)


class QueryResponse(BaseModel):
    # --- Legacy fields (always present) ---
    answer: str
    citations: List[CitationModel] = Field(default_factory=list)
    insufficient_evidence: bool = False

    # --- Tri-State Gate fields (new, optional for backward compat) ---
    gate_state: Optional[str] = None           # "ANSWER" | "CONFLICT" | "ABSTAIN"
    risk_level: Optional[str] = None           # "HIGH" | "MEDIUM" | "LOW"
    evidence_sufficiency: Optional[str] = None # Human-readable gate reason
    conflict_status: Optional[bool] = None     # True when gate_state == "CONFLICT"
    supporting_evidence: Optional[List[CitationModel]] = None
    conflicting_evidence: Optional[List[CitationModel]] = None
    abstention_reason: Optional[str] = None    # Populated when gate_state == "ABSTAIN"
    legacy_gate_accepted: Optional[bool] = None
    quarantined_count: Optional[int] = None
    claim_analysis: Optional[ClaimAnalysisModel] = None


# ------------------------------------------------------------------
# App factory
# ------------------------------------------------------------------

def create_app(pipeline: MediRAGPipeline):
    app = FastAPI(
        title="MediSphere API",
        description=(
            "Evidence-Grounded Medical Retrieval-Augmented "
            "Generation API for Clinical Decision Support. "
            "Research prototype — not for clinical use."
        ),
        version="2.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------

    @app.get("/")
    def root():
        return {
            "name": "MediSphere API",
            "status": "running",
            "version": "2.0.0",
        }

    @app.get("/health")
    def health():
        return {"status": "healthy"}

    @app.get("/gate-info")
    def gate_info():
        """Return metadata about the active evidence gate."""
        return {
            "gate": "tri-state",
            "version": "2.0",
            "risk_levels": ["HIGH", "MEDIUM", "LOW"],
            "decisions": ["ANSWER", "CONFLICT", "ABSTAIN"],
            "description": (
                "Risk-Aware, Validity-Weighted, Tri-State Evidence Gate. "
                "Thresholds are configurable and have not been clinically validated."
            ),
        }

    @app.get("/patients")
    def list_patients(search: str = ""):
        return search_patients(search)

    @app.get("/patients/{patient_id}")
    def patient_details(patient_id: str):
        patient = get_patient(patient_id)

        if patient is None:
            return {"error": "Patient not found"}

        return patient

    @app.post("/query", response_model=QueryResponse)
    def query_medical_information(request: QueryRequest):
        """
        Submit a medical question through the tri-state evidence pipeline.

        Returns a structured response indicating whether sufficient evidence
        was found (ANSWER), contradictory evidence was detected (CONFLICT),
        or evidence was insufficient (ABSTAIN).

        Note: This is a research prototype. Do not use for clinical decisions.
        """
        prompt = request.question or request.query

        if not prompt or not prompt.strip():
            raise HTTPException(
                status_code=400,
                detail="Either 'question' or 'query' must be provided and non-empty.",
            )

        try:
            raw = pipeline.query_with_tristate(prompt.strip())
        except Exception:
            # Return 500 with safe error message — no stack trace exposed
            return JSONResponse(
                status_code=500,
                content={
                    "detail": (
                        "An internal error occurred while processing the query. "
                        "Check server logs for details."
                    )
                },
            )

        # Validate and return through Pydantic model
        try:
            return QueryResponse(**raw)
        except Exception:
            safe_raw = dict(raw)
            safe_raw["claim_analysis"] = {
                "status": "failed",
                "reason": "Claim analysis output could not be validated.",
            }
            return QueryResponse(**safe_raw)

    return app
