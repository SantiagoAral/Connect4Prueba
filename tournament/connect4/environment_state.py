# connect4/environment_state.py
from abc import ABC, abstractmethod
from typing import Any

class EnvironmentState(ABC):
    """Abstract base class representing the state of an environment."""
    @abstractmethod
    def is_final(self) -> bool:
        pass

    @abstractmethod
    def is_applicable(self, event: Any) -> bool:
        pass

    @abstractmethod
    def transition(self, event: Any) -> "EnvironmentState":
        pass
