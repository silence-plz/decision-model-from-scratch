"""Typed decision requests and local option labels."""

from dataclasses import dataclass
from typing import Literal


QuestionType = Literal["choice", "score", "noul"]
QUESTION_TYPES = {"choice": 0, "score": 1, "noul": 2}


@dataclass(frozen=True)
class DecisionExample:
    state: str
    question: str
    options: list[str]
    question_type: QuestionType
    label: int | None = None

    def __post_init__(self):
        if self.question_type not in QUESTION_TYPES:
            raise ValueError(f"Unknown question type: {self.question_type}")
        if not self.state.strip() or not self.question.strip():
            raise ValueError("State and question must be nonempty")
        if len(self.options) < 2 or any(not option.strip() for option in self.options):
            raise ValueError("At least two nonempty options are required")
        if len(set(self.options)) != len(self.options):
            raise ValueError("Option texts must be distinct")
        if self.question_type == "noul" and len(self.options) != 2:
            raise ValueError("Noul requires exactly two options")
        if self.label is not None and not 0 <= self.label < len(self.options):
            raise ValueError("Label must be a local option index")
