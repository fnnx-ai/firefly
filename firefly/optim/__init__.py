"""Pass model.parameters() to an optimizer after moving the model to its device."""

from . import schedules
from .optimizer import SGD, Adam, AdamW, Optimizer

__all__ = ["Adam", "AdamW", "Optimizer", "SGD", "schedules"]
