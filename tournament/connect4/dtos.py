# connect4/dtos.py
from pydantic import BaseModel, ConfigDict, Field
from connect4.policy import Policy
import numpy as np
from typing import List, Tuple, Optional

State = np.ndarray
Action = int
Participant = Tuple[str, Policy]
Versus = List[Tuple[Optional[Participant], Optional[Participant]]]

class Game(list):
    model_config = ConfigDict(arbitrary_types_allowed=True)

class Match(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    player_a: str = Field(description="First Player")
    player_b: str = Field(description="Second Player")
    player_a_wins: int = Field(default=0)
    player_b_wins: int = Field(default=0)
    draws: int = Field(default=0)
    games: list[Game] = Field(default=[], description="History per game")

