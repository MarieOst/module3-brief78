"""Schemas Pydantic pour l'API FastAPI."""

from pydantic import BaseModel, Field


class AnalysisRecord(BaseModel):
    date_analyse: str
    taille_cm: float
    poids_kg: float
    imc: float
    glycemie_g_l: float
    tension_systolique_mmhg: float
    hemoglobine_g_dl: float
    anomalie_multivariee: int
    alerte_clinique: int


class PatientViewResponse(BaseModel):
    patient_hash: str
    age: int
    genre: str
    historique: list[AnalysisRecord]


class SopRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)
    seuil_similarite: float = Field(default=0.25, ge=0, le=1)


class SopChunk(BaseModel):
    code_sop: str
    titre: str
    article_titre: str
    contenu: str
    score: float


class SopResponse(BaseModel):
    chunks: list[SopChunk]


class TabularRequest(BaseModel):
    patient_hash: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)


class TabularResponse(BaseModel):
    patient_hash: str
    answer: str


class RagRequest(BaseModel):
    question: str = Field(..., min_length=1)
    patient_hash: str | None = None
    top_k: int = Field(default=4, ge=1, le=20)
    seuil_similarite: float = Field(default=0.25, ge=0, le=1)


class RagSource(BaseModel):
    code_sop: str
    article_titre: str
    similarite: float


class RagResponse(BaseModel):
    answer: str
    patient_hash: str | None = None
    sources: list[RagSource] = Field(default_factory=list)
    llm_called: bool = True


class HealthResponse(BaseModel):
    status: str
    version: str
    service: str
