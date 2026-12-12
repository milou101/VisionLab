"""ResultStore: full Pydantic results + execution history, kept OUT of the LLM context.

The LLM only ever sees compact summaries; the full results live here (and, in Phase 4,
are mirrored into the LangGraph state as compact objects).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from config.settings import DuplicateConfig, QualityConfig
from core.scan import DatasetIndex
from schemas.report_schema import (DatasetStats, DimensionReport, DuplicateReport,
                                   PreprocessingPlan, QualityReport)
from tools.common import validate_dataset_dir


class ToolExecution(BaseModel):
    tool: str
    args: dict[str, Any]
    status: str                 # "ok" | "error" | "cached"
    duration_s: float
    message: str = ""           # error text or short note
    timestamp: float = 0.0


@dataclass
class ResultStore:
    dataset_dir: str
    stats: DatasetStats | None = None
    quality: QualityReport | None = None
    duplicates: DuplicateReport | None = None
    dimensions: DimensionReport | None = None
    plan: PreprocessingPlan | None = None
    history: list[ToolExecution] = field(default_factory=list)
    index: DatasetIndex | None = None            # single-pass measurements (fast path)
    quality_cfg: QualityConfig = field(default_factory=QualityConfig)
    dup_cfg: DuplicateConfig = field(default_factory=DuplicateConfig)
    _last_args: dict[str, dict] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.dataset_dir = str(validate_dataset_dir(self.dataset_dir))

    def missing_for_plan(self) -> list[str]:
        needed = {"inspect_dataset_structure": self.stats, "analyze_image_quality": self.quality,
                  "find_duplicates": self.duplicates, "analyze_dimensions": self.dimensions}
        return [name for name, val in needed.items() if val is None]

    def record(self, tool: str, args: dict, status: str, started: float, message: str = "") -> None:
        self.history.append(ToolExecution(tool=tool, args=args, status=status, message=message,
                                          duration_s=round(time.time() - started, 3),
                                          timestamp=time.time()))

    def history_table(self) -> list[dict]:
        return [h.model_dump() for h in self.history]
