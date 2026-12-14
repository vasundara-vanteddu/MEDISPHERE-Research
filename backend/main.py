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

from typing import Any, Dict, List, Optional, Union
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from fastapi.middleware.cors import CORSMiddleware

from backend.evaluation_service import get_evaluation_reports, run_safe_evaluation
from medisphere_evidence.schemas import _sanitize_json_value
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


class IngestRequest(BaseModel):
    documents: List[Dict[str, Any]] = Field(default_factory=list)
    chunk: bool = False
    max_words: int = 250
    overlap_words: int = 40
    deduplicate: bool = True


class EvaluationRunRequest(BaseModel):
    kind: str = "synthetic_benchmark"
    include_ablations: bool = True


class QueryResponse(BaseModel):
    # --- Legacy fields (always present) ---
    answer: str
    citations: List[CitationModel] = Field(default_factory=list)
    insufficient_evidence: bool = False

    # --- Tri-State Gate fields (optional for backward compat) ---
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

    # --- Stage 3 Toolkit Telemetry fields (optional, JSON-safe) ---
    reason_codes: Optional[List[str]] = None
    eligibility_counts: Optional[Dict[str, int]] = None
    eligibility_records: Optional[List[Dict[str, Any]]] = None
    uncertainty: Optional[Dict[str, Any]] = None
    decision_trace: Optional[List[Dict[str, Any]]] = None
    retrieval_breakdown: Optional[List[Dict[str, Any]]] = None
    score_scale: Optional[str] = None
    applicability: Optional[Dict[str, Any]] = None
    provenance: Optional[Dict[str, Any]] = None


# ------------------------------------------------------------------
# App factory
# ------------------------------------------------------------------

def create_app(pipeline: Any):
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
        info: Dict[str, Any] = {
            "gate": "tri-state",
            "version": "2.0",
            "risk_levels": ["HIGH", "MEDIUM", "LOW"],
            "decisions": ["ANSWER", "CONFLICT", "ABSTAIN"],
            "description": (
                "Risk-Aware, Validity-Weighted, Tri-State Evidence Gate. "
                "Thresholds are configurable and have not been clinically validated."
            ),
        }
        if hasattr(pipeline, "get_gate_metadata"):
            try:
                info["runtime"] = _sanitize_json_value(pipeline.get_gate_metadata())
            except Exception:
                pass
        return info

    @app.get("/evidence")
    def list_evidence(
        q: str = "",
        method: str = "all",
        limit: int = 20,
        include_retracted: bool = True,
        applicability: Optional[str] = None,
    ):
        """Search or browse actual indexed biomedical evidence records."""
        if not hasattr(pipeline, "search_evidence"):
            raise HTTPException(
                status_code=501,
                detail="Live evidence search is not supported by the active pipeline.",
            )
        try:
            res = pipeline.search_evidence(
                query=q,
                method=method,
                limit=limit,
                include_retracted=include_retracted,
                applicability=applicability,
            )
            return _sanitize_json_value(res)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception:
            return JSONResponse(
                status_code=500,
                content={"detail": "An internal error occurred while searching evidence."},
            )

    @app.post("/ingest")
    def ingest_evidence_documents(request: IngestRequest):
        """Preprocess, optionally chunk, and index biomedical documents at runtime."""
        if not request.documents:
            raise HTTPException(
                status_code=400,
                detail="'documents' must contain at least one biomedical record.",
            )
        if not hasattr(pipeline, "ingest_documents"):
            raise HTTPException(
                status_code=501,
                detail="Document ingestion is not supported by the active pipeline.",
            )
        try:
            res = pipeline.ingest_documents(
                request.documents,
                chunk=request.chunk,
                max_words=request.max_words,
                overlap_words=request.overlap_words,
                deduplicate=request.deduplicate,
            )
            return _sanitize_json_value(res)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception:
            return JSONResponse(
                status_code=500,
                content={"detail": "An internal error occurred during document ingestion."},
            )

    @app.get("/evaluation")
    def list_evaluation_reports():
        """Return available evaluation reports cleanly separating synthetic and human benchmarks."""
        try:
            return get_evaluation_reports()
        except Exception:
            return JSONResponse(
                status_code=500,
                content={"detail": "Unable to load evaluation reports cleanly."},
            )

    @app.post("/evaluation/run")
    def run_evaluation(request: EvaluationRunRequest):
        """Run a safe, bounded, in-memory deterministic synthetic evaluation."""
        try:
            return run_safe_evaluation(
                kind=request.kind,
                include_ablations=request.include_ablations,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception:
            return JSONResponse(
                status_code=500,
                content={"detail": "An internal error occurred while running synthetic evaluation."},
            )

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
        safe_payload = _sanitize_json_value(raw)
        try:
            return QueryResponse(**safe_payload)
        except Exception:
            safe_raw = dict(safe_payload)
            safe_raw["claim_analysis"] = {
                "status": "failed",
                "reason": "Claim analysis output could not be validated.",
            }
            return QueryResponse(**safe_raw)

    return app
