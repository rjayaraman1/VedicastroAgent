from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class BirthInput(BaseModel):
    name: str = Field(default="Guest", description="Optional display name")
    birth_date: str = Field(..., description="YYYY-MM-DD")
    birth_time: str = Field(..., description="HH:MM")
    birth_place: str = Field(..., description="City, Country")
    timezone: str = Field(default="+05:30", description="UTC offset e.g. +05:30")


class PlanetPlacement(BaseModel):
    body: str
    degree: float
    sign: str
    house: int


class ChartResponse(BaseModel):
    profile: dict
    placements: List[PlanetPlacement]
    house_labels: List[str]


class ReadingSection(BaseModel):
    heading: str
    body: str


class ReadingResponse(BaseModel):
    headline: str
    summary: str
    sections: List[ReadingSection]
    source_passages: List[str]
    prompt: Optional[str] = None


class AnalyzeResponse(BaseModel):
    chart: ChartResponse
    reading: ReadingResponse


class ChatRequest(BaseModel):
    message: str = Field(..., description="User's chat message")
    session_id: str = Field(..., description="Unique session identifier for conversation history")
    chart_summary: Optional[str] = Field(None, description="Chart summary string for personalised context")


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    session_id: str


class EvalRow(BaseModel):
    question: str
    answer: str
    relevance: Optional[int] = None
    quality: Optional[int] = None


class EvalResponse(BaseModel):
    status: str  # "ok" | "no_data" | "error"
    message: Optional[str] = None
    examples_count: Optional[int] = None
    dataset_url: Optional[str] = None
    scores: Optional[dict] = None
    rows: Optional[List[EvalRow]] = None
