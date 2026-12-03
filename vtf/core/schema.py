from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

DomainName = Literal["charts", "tables", "shapes", "grid", "flowchart"]
PresetName = Literal["easy", "medium", "hard", "expert"]
AnswerType = Literal["int", "float", "label", "bool", "list"]
TaskStatus = Literal["active", "quarantined"]


class DifficultyVector(BaseModel):
    n_elements: int = Field(ge=2, le=40)
    value_gap_pct: float = Field(ge=0.5, le=100.0)
    clutter: float = Field(ge=0.0, le=1.0)
    label_overlap: float = Field(ge=0.0, le=1.0)
    distractor_count: int = Field(ge=0, le=30)
    resolution_scale: float = Field(ge=0.25, le=2.0)
    blur_sigma: float = Field(ge=0.0, le=6.0)
    noise_sigma: float = Field(ge=0.0, le=60.0)
    jpeg_quality: int = Field(ge=10, le=100)
    contrast_ratio: float = Field(ge=0.2, le=2.0)
    rotation_deg: float = Field(ge=-45.0, le=45.0)


class ToleranceRule(BaseModel):
    abs_tol: float = 0.0
    rel_tol: float = 0.0
    case_sensitive: bool = False
    order_sensitive: bool = True


class QuestionSpec(BaseModel):
    qtype: str
    prompt: str
    answer: int | float | str | bool | list[str]
    answer_type: AnswerType
    accepted_equivalents: list[str] = Field(default_factory=list)
    tolerance: ToleranceRule = Field(default_factory=ToleranceRule)
    is_unanswerable: bool = False
    reasoning_steps: list[str] = Field(default_factory=list)


class TaskSpec(BaseModel):
    id: str = ""
    display_id: str = ""
    domain: DomainName
    qtype: str
    seed: int
    preset: PresetName | None = None
    difficulty: DifficultyVector
    width: int
    height: int
    structured_data: dict[str, Any]
    question: QuestionSpec
    spec_sha256: str = ""
    png_sha256: str = ""
    pair_id: str | None = None
    parent_id: str | None = None
    status: TaskStatus = "active"
    generator_version: str = "3.0.0"
