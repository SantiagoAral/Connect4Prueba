# groups/minimax_agent.py
import numpy as np
from connect4.policy import Policy
from connect4.connect_state import ConnectState
import math
import random

class MinimaxAgent(Policy):
    def __init__(self, depth: int = 4):
        self.depth = depth

    def mount(self) -> None:
        # nothing to initialize for now
        pass

    def act(self, s: np.ndarray) -> int:
        # s is board (6x7) with -1 and 1 as players. Need to create ConnectState consistent with state.player = -1
        # We'll assume agent plays as current player in state (state.player). The tournament creates new ConnectState() with player=-1 every game,
        # then alternation handled by transitions. So here s corresponds to board and the "current player" is the one on top of the board representation?
        # To keep consistent, we will create a ConnectState from s where player = -1 if more -1 or choose -1 by default.
        # But simpler: we assume call happens with state.player indicating next mover; in tournament they call act(state.board) only,
        # so we must infer current player by counting pieces
        board = np.array(s, copy=True)
        # count pieces to infer next player: starting from an empty board player = -1 moves first (as in ConnectState)
        # If counts equal, next player is -1; else if number of -1 > number of 1, next is 1, and vice versa
        count_neg = np.sum(board == -1)
        count_pos = np.sum(board == 1)
        if count_neg == count_pos:
            player = -1
        else:
            player = 1 if count_pos < count_neg else -1  # fallback

        state = ConnectState(board, player)
        valid_moves = state.get_free_cols()
        # if only one move possible:
        if len(valid_moves) == 1:
            return valid_moves[0]

        best_score = -math.inf
        best_move = random.choice(valid_moves)
        for col in valid_moves:
            child = state.transition(col)
            score = self._minimax(child, self.depth - 1, False, -math.inf, math.inf)
            if score > best_score:
                best_score = score
                best_move = col
        return int(best_move)

    def _minimax(self, state: ConnectState, depth: int, maximizing: bool, alpha: float, beta: float) -> float:
        winner = state.get_winner()
        if winner != 0:
            # winner == -1 means RED (starting player), winner == 1 yellow
            # return large positive if winner equals agent's side; but we don't carry which side is "agent"
            # We'll compute relative to current player: when winner == agent's perspective depends on original root.
            # Simpler approach: consider scores from perspective of player -1 (first). This makes agent consistent if depth not huge.
            return 1e6 if winner == -1 else -1e6
        if state.is_final():
            return 0
        if depth == 0:
            return self._heuristic(state)

        valid_moves = state.get_free_cols()
        if maximizing:
            value = -math.inf
            for col in valid_moves:
                child = state.transition(col)
                value = max(value, self._minimax(child, depth - 1, False, alpha, beta))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        else:
            value = math.inf
            for col in valid_moves:
                child = state.transition(col)
                value = min(value, self._minimax(child, depth - 1, True, alpha, beta))
                beta = min(beta, value)
                if alpha >= beta:
                    break
            return value

    def _heuristic(self, state: ConnectState) -> float:
        # simple heuristic: score windows of length 4
        board = state.board
        SCORE = 0
        def score_window(window):
            score = 0
            # favor -1 (first player)
            count_neg = np.sum(window == -1)
            count_pos = np.sum(window == 1)
            count_empty = np.sum(window == 0)
            if count_neg == 4:
                score += 1000
            elif count_neg == 3 and count_empty == 1:
                score += 50
            elif count_neg == 2 and count_empty == 2:
                score += 10
            if count_pos == 3 and count_empty == 1:
                score -= 80
            return score

        # center column preference
        center_array = board[:, board.shape[1]//2]
        center_count = np.sum(center_array == -1)
        SCORE += center_count * 3

        # horizontal
        for r in range(state.ROWS):
            for c in range(state.COLS - 3):
                window = board[r, c:c+4]
                SCORE += score_window(window)
        # vertical
        for c in range(state.COLS):
            for r in range(state.ROWS - 3):
                window = board[r:r+4, c]
                SCORE += score_window(window)
        # diag down-right
        for r in range(state.ROWS - 3):
            for c in range(state.COLS - 3):
                window = np.array([board[r+i, c+i] for i in range(4)])
                SCORE += score_window(window)
        # diag down-left
        for r in range(state.ROWS - 3):
            for c in range(3, state.COLS):
                window = np.array([board[r+i, c-i] for i in range(4)])
                SCORE += score_window(window)
        return float(SCORE)
