from __future__ import annotations

from vtf.core.difficulty import resolve_difficulty
from vtf.core.schema import DifficultyVector, DomainName, PresetName, TaskSpec
from vtf.domains import charts, flowchart, grid, shapes, tables

DOMAIN_GENERATORS = {
    "charts": charts.generate,
    "tables": tables.generate,
    "shapes": shapes.generate,
    "grid": grid.generate,
    "flowchart": flowchart.generate,
}


def generate_task(
    domain: DomainName,
    seed: int,
    difficulty: DifficultyVector | None = None,
    preset: PresetName | None = None,
    qtype: str | None = None,
) -> tuple[TaskSpec, bytes]:
    vec = difficulty or resolve_difficulty(preset or "medium")
    return DOMAIN_GENERATORS[domain](seed=seed, difficulty=vec, qtype=qtype, preset=preset)
