from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.rag import (
    ask_medical_rag,
    ask_medical_tabular,
    get_patient_history,
    retrieve_medical_context,
)
from api.schemas import (
    HealthResponse,
    PatientViewResponse,
    RagRequest,
    RagResponse,
    SopRequest,
    SopResponse,
    TabularRequest,
    TabularResponse,
)
from module3_brief8 import __version__


app = FastAPI(
    title="Plateforme IA-TOS - API RAG médical",
    description="API d'accès aux bilans patients et aux protocoles médicaux.",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["Supervision"])
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=__version__,
        service="iatos-api",
    )


@app.get(
    "/patients/{patient_hash}/vue",
    response_model=PatientViewResponse,
    tags=["Patients"],
)
def get_patient_view(patient_hash: str) -> PatientViewResponse:
    patient_context = get_patient_history(patient_hash)
    if patient_context is None:
        raise HTTPException(status_code=404, detail="Patient introuvable")

    return PatientViewResponse(
        **patient_context["patient"],
        historique=patient_context["historique"],
    )


@app.post("/ask/sops", response_model=SopResponse, tags=["Recherche"])
def ask_sops(payload: SopRequest) -> SopResponse:
    context = retrieve_medical_context(
        question=payload.question,
        top_k=payload.top_k,
        seuil_similarite=payload.seuil_similarite,
    )
    return SopResponse(chunks=context["chunks"])


@app.post(
    "/ask/tabulaire",
    response_model=TabularResponse,
    tags=["Recherche"],
)
def ask_tabular(payload: TabularRequest) -> TabularResponse:
    patient_context = get_patient_history(payload.patient_hash)
    if patient_context is None:
        raise HTTPException(status_code=404, detail="Patient introuvable")

    answer = ask_medical_tabular(payload.question, patient_context)
    return TabularResponse(
        patient_hash=payload.patient_hash,
        answer=answer,
    )


@app.post(
    "/ask/rag-hybride",
    response_model=RagResponse,
    tags=["Recherche"],
)
def ask_hybrid_rag(payload: RagRequest) -> RagResponse:
    result = ask_medical_rag(
        question=payload.question,
        patient_hash=payload.patient_hash,
        top_k=payload.top_k,
        seuil_similarite=payload.seuil_similarite,
    )
    return RagResponse(
        answer=result["reponse"],
        patient_hash=result["patient_hash"],
        sources=result["sources"],
        llm_called=result["llm_called"],
    )
