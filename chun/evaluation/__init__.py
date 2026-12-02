"""Public calibration, metric, and action-policy interface."""

from .calibration import fit_temperature, softmax
from .metrics import diagnostics
from .policy import choose_action

__all__ = ["fit_temperature", "softmax", "diagnostics", "choose_action"]
