from __future__ import annotations

from typing import Any
from vtf.core.schema import DifficultyVector, PresetName

DIFFICULTY_PRESETS: dict[PresetName, DifficultyVector] = {
    "easy": DifficultyVector(
        n_elements=4,
        value_gap_pct=28.0,
        clutter=0.0,
        label_overlap=0.0,
        distractor_count=0,
        resolution_scale=1.0,
        blur_sigma=0.0,
        noise_sigma=0.0,
        jpeg_quality=100,
        contrast_ratio=1.0,
        rotation_deg=0.0,
    ),
    "medium": DifficultyVector(
        n_elements=6,
        value_gap_pct=16.0,
        clutter=0.2,
        label_overlap=0.05,
        distractor_count=2,
        resolution_scale=1.0,
        blur_sigma=0.0,
        noise_sigma=0.0,
        jpeg_quality=100,
        contrast_ratio=1.0,
        rotation_deg=0.0,
    ),
    "hard": DifficultyVector(
        n_elements=9,
        value_gap_pct=8.0,
        clutter=0.45,
        label_overlap=0.2,
        distractor_count=4,
        resolution_scale=0.85,
        blur_sigma=0.4,
        noise_sigma=6.0,
        jpeg_quality=88,
        contrast_ratio=0.85,
        rotation_deg=6.0,
    ),
    "expert": DifficultyVector(
        n_elements=12,
        value_gap_pct=3.5,
        clutter=0.75,
        label_overlap=0.4,
        distractor_count=7,
        resolution_scale=0.7,
        blur_sigma=0.9,
        noise_sigma=12.0,
        jpeg_quality=72,
        contrast_ratio=0.72,
        rotation_deg=14.0,
    ),
}


def resolve_difficulty(
    preset: PresetName | None = None,
    overrides: dict[str, Any] | None = None,
) -> DifficultyVector:
    base = DIFFICULTY_PRESETS[preset or "medium"].model_dump()
    if overrides:
        for k, v in overrides.items():
            if v is not None and k in base:
                base[k] = v
    return DifficultyVector(**base)
